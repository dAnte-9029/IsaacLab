"""One-shot CPU native inverse-motion diagnostics. No free runs."""
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("stage",choices=["pilot","rest"])
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.device,args.headless="cpu",True
args.kit_args=(f"--ext-folder {Path.cwd()}/source/flapping_bot/native_extensions "
               "--enable omni.flapping_bot.holonomic_constraint --/app/enableTelemetry=false")
app = AppLauncher(args).app
try:
    from interface import Batch
    from mechanics import work
    out = work/args.stage
    out.mkdir(exist_ok=True)
    batch = Batch(out,8.7,"base",6 if args.stage=="pilot" else 30)
    print("native ready",flush=True)
    from prescribe import run
    run(batch.sim,out)
except BaseException:
    import traceback
    traceback.print_exc()
finally:
    app.close(skip_cleanup=True)
