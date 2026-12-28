"""Compile the pinned ordinary PlanKey and FFTMixCache lookup with a numbered plan factory."""
import sys,hashlib,subprocess,json
from pathlib import Path
files={'FFTCommonOpApi.cpp':'5c94f8500ee51f5fd7b0d766f2429097215484ce03128c5225414755e6ce4d96',
       'FFTCommonOpApi.h':'670d14e34d0f0eb721d7363a8db99edd38a756c8542fc80fe903650ab875caf1',
       'fft_plan_op_api.h':'7dff3c10bbe2b10874778c7b240ea71164535bc1f9bd7128e1106626a07b53fa'}
def test(root,d):
    d=d.resolve();d.mkdir()
    root=root/'op_plugin/utils/custom_functions/opapi'
    def part(name,a,b):
        data=(root/name).read_bytes()
        if hashlib.sha256(data).hexdigest()!=files[name]:raise ValueError('source mismatch')
        return '\n'.join(data.decode().splitlines()[a-1:b])+'\n'
    src=part('FFTCommonOpApi.cpp',1,14)+"""
#include <iostream>
#include <algorithm>
#include <mutex>
#include <cstdint>
#include <list>
#include <stdexcept>
namespace at {enum class ScalarType{ComplexHalf, Float, Double};}
using FFTParam = int;
using asdFftHandle = void*;
struct FFTPlanItem {int serial=0;};
void destoryHandle(void*){throw std::logic_error("not testing handles");}
void* createHandle(int){throw std::logic_error("not testing handles");}
"""
    src+=part('fft_plan_op_api.h',30,58)+part('FFTCommonOpApi.h',37,69)
    src+="""int count=0;
FFTPlanItem make_plan(PlanKey&){return FFTPlanItem{++count};}
"""
    src+=part('FFTCommonOpApi.cpp',22,51)
    src+="""
int main(){
  int cap;
  while(std::cin>>cap){
    FFTMixCache c(cap); count=0;
    std::string calls; std::cin>>calls;
    for(auto x:calls){
      FFTCacheKey k{};
      auto& p=k.planKey;
      k.isAsdSip=false;
      p.prb_size=x=='B'?513:x=='C'?480:512;
      p.is_forward=x!='D';
      p.plan_mode=x=='E'?c2c:r2c;
      p.scalar_dtype=x=='F'?at::ScalarType::Double:at::ScalarType::Float;
      std::cout<<c.get(k).plan.serial<<" ";
    }
    std::cout<<std::endl;
  }
}
"""
    (d/'unit.cpp').write_text(src)
    subprocess.run(['g++','-std=c++17','-pthread','unit.cpp','-o','unit'],cwd=d,check=True,timeout=60)
    jobs=[(1,'AAAABBBBBAAA'),(2,'AAAABBBBBAAA'),(2,'ABACAB'),(2,'ABCABC'),(6,'AADAEAFABACA')]
    out=subprocess.run([d/'unit'],input=''.join(f'{n} {s}\n'for n,s in jobs),
                       cwd=d,text=True,capture_output=True,check=True,timeout=15)
    obs=[[n,s,list(map(int,row.split()))]for (n,s),row in zip(jobs,out.stdout.splitlines(),strict=True)]
    return dict(files=files,rows=obs,compiled=hashlib.sha256(src.encode()).hexdigest())
if __name__=='__main__':
    a,b=map(Path,sys.argv[1:])
    v=test(a,b)
    with (b/'observed.json').open('x')as f:json.dump(v,f,indent=1)
    print(v['rows'])
