import base64, os, pathlib, sys, subprocess, time
WORK_CODE = pathlib.Path('/tmp/dm_exp_code')
WORK_CODE.mkdir(parents=True, exist_ok=True)
(WORK_CODE / 'probe_env.py').write_bytes(base64.b64decode('aW1wb3J0IG9zLCBwYXRobGliLCBzeXMKaW1wb3J0IG51bXB5IGFzIG5wCmltcG9ydCB0b3JjaAoKcHJpbnQoIlB5dGhvbjoiLCBzeXMudmVyc2lvbikKcHJpbnQoIlB5VG9yY2g6IiwgdG9yY2guX192ZXJzaW9uX18pCnByaW50KCJOdW1QeToiLCBucC5fX3ZlcnNpb25fXykKcHJpbnQoIkNVREEgYXZhaWxhYmxlOiIsIHRvcmNoLmN1ZGEuaXNfYXZhaWxhYmxlKCkpCmlmIHRvcmNoLmN1ZGEuaXNfYXZhaWxhYmxlKCk6CiAgICBwcmludCgiR1BVIGNvdW50OiIsIHRvcmNoLmN1ZGEuZGV2aWNlX2NvdW50KCkpCiAgICBmb3IgaSBpbiByYW5nZSh0b3JjaC5jdWRhLmRldmljZV9jb3VudCgpKToKICAgICAgICBwID0gdG9yY2guY3VkYS5nZXRfZGV2aWNlX3Byb3BlcnRpZXMoaSkKICAgICAgICBwcmludChmIiAgR1BVIHtpfToge3AubmFtZX0sIFZSQU09e3AudG90YWxfbWVtb3J5IC8gMWU5Oi4yZn0gR0IiKQoKcm9vdCA9IHBhdGhsaWIuUGF0aCgiL2thZ2dsZS9pbnB1dCIpCnByaW50KCJcbj09PSAva2FnZ2xlL2lucHV0IHRyZWUgPT09IikKaWYgcm9vdC5leGlzdHMoKToKICAgIGZvciBwIGluIHNvcnRlZChyb290LnJnbG9iKCIqIikpOgogICAgICAgIGlmIHAuaXNfZmlsZSgpOgogICAgICAgICAgICBwcmludChmIiAge3B9ICh7cC5zdGF0KCkuc3Rfc2l6ZX0gYnl0ZXMpIikKZWxzZToKICAgIHByaW50KCIgIC9rYWdnbGUvaW5wdXQgZG9lcyBub3QgZXhpc3QiKQoKIyBWZXJpZnkgc2NhdHRlcl9yZWR1Y2VfKCdhbWF4Jykgb24gQ1VEQSAodXNlZCBieSBvdXIgcHVyZS1QeVRvcmNoIEdBVHYyQ29udikKaWYgdG9yY2guY3VkYS5pc19hdmFpbGFibGUoKToKICAgIHggPSB0b3JjaC50ZW5zb3IoWzEuMCwgMy4wLCAyLjAsIC01LjBdLCBkZXZpY2U9ImN1ZGEiKQogICAgaWR4ID0gdG9yY2gudGVuc29yKFswLCAwLCAxLCAxXSwgZGV2aWNlPSJjdWRhIikKICAgIG91dCA9IHRvcmNoLmZ1bGwoKDIsKSwgZmxvYXQoIi1pbmYiKSwgZGV2aWNlPSJjdWRhIikKICAgIG91dC5zY2F0dGVyX3JlZHVjZV8oMCwgaWR4LCB4LCByZWR1Y2U9ImFtYXgiLCBpbmNsdWRlX3NlbGY9VHJ1ZSkKICAgIHByaW50KCJcbkNVREEgc2NhdHRlcl9yZWR1Y2VfIGFtYXggdGVzdDoiLCBvdXQudG9saXN0KCkpCiAgICBhc3NlcnQgb3V0LnRvbGlzdCgpID09IFszLjAsIDIuMF0KICAgIHByaW50KCJBTEwgUFJPQkUgQ0hFQ0tTIFBBU1NFRCIpCg=='))
print('=== GPU & Environment Info ===', flush=True)
import torch, numpy as np
print('PyTorch:', torch.__version__, 'CUDA available:', torch.cuda.is_available(), 'NumPy:', np.__version__, flush=True)
if torch.cuda.is_available():
    print('Device:', torch.cuda.get_device_name(0), 'VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2), flush=True)
env = os.environ.copy()
env['PYTHONPATH'] = str(WORK_CODE) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
env['PYTHONUNBUFFERED'] = '1'
cmd = [sys.executable, '-u', str(WORK_CODE / 'probe_env.py')] + []
print('Running:', ' '.join(cmd), flush=True)
t0 = time.time()
rc = subprocess.call(cmd, env=env)
print(f'Finished with rc={rc} in {time.time() - t0:.1f}s', flush=True)
if rc != 0:
    sys.exit(rc)
