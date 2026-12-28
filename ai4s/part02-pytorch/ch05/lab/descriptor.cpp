// Host-only metadata round trip. No runtime initialisation, device data or operator invocation.
#include <aclnn/acl_meta.h>
#include <fstream>
#include <filesystem>
int main(int argc, char** argv) {
    if (argc!=2 || std::filesystem::exists(argv[1])) return 1;
    int64_t sizes[]={3,4}, strides[]={4,1}, storage[]={24};
    auto *t=aclCreateTensor(sizes,2,ACL_FLOAT,strides,4,ACL_FORMAT_ND,storage,1,nullptr);
    if (!t) return 2;
    aclFormat fmt=ACL_FORMAT_UNDEFINED;
    aclDataType type=ACL_DT_UNDEFINED;
    int64_t off=-1;
    bool good=aclGetViewOffset(t,&off)==OK && aclGetFormat(t,&fmt)==OK
           && aclGetDataType(t,&type)==OK;
    if (aclDestroyTensor(t)!=OK || !good || off!=4 || fmt!=ACL_FORMAT_ND || type!=ACL_FLOAT) return 3;
    std::ofstream file(argv[1]);
    file<<"{\"input\":{\"shape\":[3,4],\"stride\":[4,1],\"storage\":[24],\"data\":null},"
        <<"\"returned\":{\"offset\":"<<off<<",\"format\":"<<fmt<<",\"dtype\":"<<type
        <<"},\"enum_nz\":"<<ACL_FORMAT_FRACTAL_NZ<<"}\n";
    return file.good()?0:4;
}
