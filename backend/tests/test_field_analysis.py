"""python -m tests.test_field_analysis"""
import numpy as np
from PIL import Image

from services.field_analysis import vegetation, water

s2 = np.zeros((13, 64, 64), np.float32)
s2[3], s2[7] = 0.1, 0.12            # bare
s2[7, :, 32:] = 0.5                 # dense on the right half
prior = s2.copy()
prior[7, :16, :32] = 0.5            # a quarter of the patch was green before
_, v = vegetation(s2, prior)
assert (v['bare'], v['dense'], v['declined']) == (50.0, 50.0, 12.5), v

radar = np.full((2, 64, 64), -10.0, np.float32)
radar[:, :16] = -22                 # a river: wet before and now
radar[0, 48:] = -21                 # flooded today
radar[1, 20:30] = -5                # drier, not water
_, w = water(radar, Image.new('RGB', (128, 128)))
assert w == {'new': 25.0, 'usual': 25.0}, w
assert water(np.zeros((2, 64, 64), np.float32), Image.new('RGB', (64, 64))) == (None, None)
assert water(None, Image.new('RGB', (64, 64))) == (None, None)
print('ok')
