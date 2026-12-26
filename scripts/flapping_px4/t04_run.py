import argparse
import os
import traceback
from pathlib import Path
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["pulse","shoot","variant"])
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
out = Path(os.environ["T04_ROOT"]).resolve()/a.mode
out.mkdir(parents=True)
a.device = "cpu"
a.headless = True
a.kit_args = f'--ext-folder {Path.cwd()}/source/flapping_bot/native_extensions --enable omni.flapping_bot.holonomic_constraint'
app = AppLauncher(a).app
try:
    import t04_model
    t04_model.run(a.mode,out)
    (out/"DONE").touch()
except BaseException:
    (out/"failure.txt").write_text(traceback.format_exc())
    raise
finally:
    app.close()
