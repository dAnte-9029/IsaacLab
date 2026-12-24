import argparse
import traceback
from pathlib import Path
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--output", type=Path, required=True)
p.add_argument("--mode", choices=["inner", "heading", "line"], required=True)
p.add_argument("--speed", type=float, choices=[8.7, 9.25], default=8.7)
p.add_argument("--archive", type=Path, default=Path("logs/c1a_1222"))
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.device = "cpu"
a.headless = True
a.output.mkdir(parents=True)
root = Path(__file__).resolve().parents[2]
a.kit_args = f'{a.kit_args or ""} --ext-folder {root}/source/flapping_bot/native_extensions --enable omni.flapping_bot.holonomic_constraint'
app = AppLauncher(a).app
try:
    from c1b2_native import main

    main(a)
    (a.output / "DONE").touch()
except BaseException:
    (a.output / "failure.txt").write_text(traceback.format_exc())
    traceback.print_exc()
    raise
finally:
    app.close()
