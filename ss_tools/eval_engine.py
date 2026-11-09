"""val / reference AP50 of a batch-16 NHWC engine built from an eval_size ONNX: python ss_tools/eval_engine.py ENGINE [N]"""
import sys
sys.path.insert(0, ".")
exec(compile(open("ss_tools/eval_size.py").read().split("batch = 16")[0], "ss_tools/eval_size.py", "exec"), globals())
if __name__ == "__main__":
    eng, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 576
    print("%s: val AP50 %s  ref AP50 %s" % (eng, run("val", n, eng, 16), run("reference", n, eng, 16)), flush=True)
