"""E03 + E04. source common/sim.sh first. Isolated spheres, CPU stepping and OSMesa rendering."""

import csv, platform, statistics, time
from pathlib import Path
import mujoco as mj
import numpy as np

clock = time.perf_counter


def scene(n=1, dt=0.002, touch=True, z=0.25, gravity=-9.81):
    bodies = []
    for i in range(n):
        x = (i % 8 - 3.5) * 0.09 if n > 1 else 0
        y = (i // 8 - 3.5) * 0.09 if n > 1 else 0
        bodies.append(
            f'<body pos="{x} {y} {z}"><freejoint/><geom type="sphere" size=".03" mass=".1" rgba=".1 .5 .8 1"/></body>'
        )
    floor = '<geom type="plane" size="1 1 .01"/>' if touch else ""
    xml = f"""<mujoco><option timestep="{dt}" integrator="Euler" gravity="0 0 {gravity}"/>
    <visual><global offwidth="512" offheight="512"/><quality offsamples="0"/><map shadowscale=".5"/></visual>
    <worldbody><light pos="0 0 1" dir="0 0 -1" castshadow="false"/>
    <camera name="top" pos="0 0 1.1" fovy="48"/>{floor}{"".join(bodies)}</worldbody></mujoco>"""
    m = mj.MjModel.from_xml_string(xml)
    return m, mj.MjData(m)


def write(title, items):
    with Path("results", title + ".csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def physics():
    rows = []
    for h in (0.01, 0.005, 0.002, 0.001):
        m, d = scene(1, h, False, z=1.0)
        mj.mj_step(m, d, nstep=round(0.2 / h))
        exact = 1 - 9.81 * 0.2**2 / 2
        assert abs((exact - d.qpos[2]) - 9.81 * 0.2 * h / 2) < 1e-8
        v = float(d.qpos[2])
        m, d = scene(1, h)
        zs = []
        when = []
        for _ in range(round(1 / h)):
            mj.mj_step(m, d)
            zs.append(d.qpos[2])
            if d.ncon:
                when.append(d.time - h)
        assert when
        rows.append(
            dict(
                dt=h,
                z_at_200ms=v,
                error_mm=1000 * (exact - v),
                first_contact=when[0],
                max_depth_mm=max(0, (0.03 - min(zs)) * 1000),
                rest_z=zs[-1],
            )
        )
    write("e03_drop", rows)
    report = []
    for n in (1, 8, 32, 64):
        for g in (0.0, -9.81):
            m, d = scene(n, gravity=g)
            mj.mj_step(m, d, nstep=600)
            for rep in range(5):
                start = clock()
                mj.mj_step(m, d, nstep=1000)
                us = (clock() - start) * 1000
                report.append(
                    dict(
                        balls=n,
                        gravity=g,
                        rep=rep,
                        ncon=d.ncon,
                        us_per_step=us,
                        sim_ratio=2000 / us,
                    )
                )
            print(
                n,
                g,
                d.ncon,
                round(statistics.median(r["us_per_step"] for r in report[-5:]), 3),
                flush=True,
            )
    write("e03_step", report)


def vision():
    m, d = scene(64)
    mj.mj_step(m, d, nstep=600)
    rows = []
    for res in (64, 128, 256):
        with mj.Renderer(m, height=res, width=res) as rend:
            for dep in (False, True):
                if dep:
                    rend.enable_depth_rendering()
                for _ in range(8):
                    rend.update_scene(d, camera="top")
                    rend.render()
                for rep in range(5):
                    a = b = 0.0
                    for j in range(30):
                        t0 = clock()
                        rend.update_scene(d, camera="top")
                        t1 = clock()
                        img = rend.render()
                        t2 = clock()
                        a += t1 - t0
                        b += t2 - t1
                    assert np.isfinite(img).all()
                    rows.append(
                        dict(
                            res=res,
                            depth=int(dep),
                            rep=rep,
                            bytes=img.nbytes,
                            scene_ms=a * 1000 / 30,
                            render_to_array_ms=b * 1000 / 30,
                            total_ms=(a + b) * 1000 / 30,
                        )
                    )
                print(
                    res,
                    dep,
                    img.shape,
                    round(statistics.median(r["total_ms"] for r in rows[-5:]), 4),
                    flush=True,
                )
    write("e04_render", rows)
    runs = []
    with mj.Renderer(m, height=128, width=128) as rend:
        for period in (0, 25, 10, 5, 1):
            for rep in range(4):
                count = 0
                start = clock()
                for j in range(250):
                    mj.mj_step(m, d)
                    if period and (j + 1) % period == 0:
                        mj.mj_forward(m, d)
                        rend.update_scene(d, camera="top")
                        rend.render()
                        count += 1
                dt = clock() - start
                runs.append(
                    dict(
                        period=period,
                        rep=rep,
                        frames=count,
                        seconds=dt,
                        sim_ratio=0.5 / dt,
                    )
                )
            print(
                period,
                count,
                statistics.median(r["seconds"] for r in runs[-3:]),
                flush=True,
            )
    write("e04_pipeline", runs)


if __name__ == "__main__":
    print(mj.__version__, platform.machine())
    physics()
    vision()
