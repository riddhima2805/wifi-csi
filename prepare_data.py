import argparse

from csi_pose.dataset import build_cache


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--out", default="data/cache")
    p.add_argument("--env", default="E01")
    p.add_argument("--subjects", nargs="+", default=["S01", "S02", "S03", "S04"])
    p.add_argument("--actions", nargs="+", default=[f"A{i:02d}" for i in range(1, 9)])
    p.add_argument("--kp-file", default=None)
    p.add_argument("--fs", type=float, default=100.0)
    p.add_argument("--low", type=float, default=0.5)
    p.add_argument("--high", type=float, default=30.0)
    a = p.parse_args()
    build_cache(a.root, a.out, a.env, a.subjects, a.actions, a.kp_file, a.fs, a.low, a.high)


if __name__ == "__main__":
    main()
