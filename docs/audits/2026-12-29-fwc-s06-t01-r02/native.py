"""One-shot CPU native inverse-motion diagnostics. No free runs."""
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.device,args.headless="cpu",True
args.kit_args=(f"--ext-folder {Path.cwd()}/source/flapping_bot/native_extensions "
               "--enable omni.flapping_bot.holonomic_constraint --/app/enableTelemetry=false")
app = AppLauncher(args).app
try:
    from interface import Batch
    from mechanics import work
    out = work/"r02"
    out.mkdir(exist_ok=True)
    batch = Batch(out,8.7,"base",6)
    print("native ready",flush=True)
    from corrected import run
    run(batch.sim,out)
except BaseException:
    import traceback
    traceback.print_exc()
finally:
    app.close(skip_cleanup=True)
