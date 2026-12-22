import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--output", type=Path, required=True)
p.add_argument("--short", action="store_true")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.device = "cpu"
a.headless = True
a.output.mkdir(parents=True)
root = Path(__file__).resolve().parents[2]
a.kit_args = f'{a.kit_args or ""} --ext-folder {root}/source/flapping_bot/native_extensions --enable omni.flapping_bot.holonomic_constraint'
app = AppLauncher(a).app
try:
    from c0_native import main

    main(a.output, a.short)
except BaseException:
    import traceback

    (a.output / "failure.txt").write_text(traceback.format_exc())
    traceback.print_exc()
    raise
finally:
    app.close()
