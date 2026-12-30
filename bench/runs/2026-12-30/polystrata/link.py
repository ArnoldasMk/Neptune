"""Links strata-poly from the objects that exist. Run by build.sh in the build directory."""
import glob, os, re, subprocess
cmds = subprocess.run("ninja -t commands strata-poly", shell=True, capture_output=True, text=True).stdout.split("\n")
c = [l for l in cmds if " -o strata-poly " in l][0].strip()
objs = [o for d in ("strata_poly_kernels", "strata_poly_qwen4_opt", "strata_poly_moe_grouped", "strata_poly_muse_kernels_obj", "strata_poly_mmq", "strata_kernels")
        for o in glob.glob(f"CMakeFiles/{d}.dir/**/*.o", recursive=True)] + ["neptune_stubs.o"]   # the stubs last: a real symbol wins
c = re.sub(r"(?<= )(?!-)\S+", lambda m: "" if m[0].endswith((".a", ".o")) and not os.path.exists(m[0]) else m[0], c)
c = c.replace(" -o strata-poly ", " " + " ".join(o for o in objs if o not in c) + " -Wl,--unresolved-symbols=ignore-all -Wl,--allow-multiple-definition -o strata-poly ")
raise SystemExit(subprocess.run(c, shell=True).returncode)
