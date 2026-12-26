import argparse
import os
import traceback
from pathlib import Path
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["solve","check","drive","edge","wave"])
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
out = Path(os.environ["T03_ROOT"]).resolve()/a.mode
out.mkdir(parents=True)
a.device = "cpu"
a.headless = True
a.kit_args = f'--ext-folder {Path.cwd()}/source/flapping_bot/native_extensions --enable omni.flapping_bot.holonomic_constraint'
app = AppLauncher(a).app
try:
    import t03_model
    t03_model.run(a.mode,out)
    (out/"DONE").touch()
except BaseException:
    (out/"failure.txt").write_text(traceback.format_exc())
    raise
finally:
    app.close()
