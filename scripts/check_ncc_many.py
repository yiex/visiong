# SPDX-License-Identifier: LGPL-3.0-or-later
"""RV1106, compare NCC batches with independent calls, including mutable inputs."""
import time
import signal
import numpy as np
import visiong as vg

signal.alarm(40)
ive = vg.IVE()
seed = 101
for h,w in [(31,47),(128,160),(640,640)]:
    def gray():
        global seed
        seed += 28
        a = np.arange(h*w,dtype=np.uint32)
        return vg.ImageBuffer.from_numpy(((a*seed) ^ (a>>5)).astype(np.uint8).reshape(h,w))
    frame = gray()
    templates = [gray() for _ in range(4)]+[vg.ImageBuffer.from_numpy(np.zeros((h,w),dtype=np.uint8))]
    fixed = [t.to_dma() for t in templates]
    expected = [ive.ncc(frame,t) for t in templates]
    assert expected[-1] == 0
    assert ive.ncc_many(frame,[]) == []
    assert ive.ncc_many(frame, templates) == expected
    assert ive.ncc_many(frame.to_dma(), fixed) == expected
    assert ive.ncc_many(frame,tuple(reversed(fixed))) == list(reversed(expected))
    before = ive.stats()
    assert ive.ncc_many(frame, fixed) == expected
    after = ive.stats()
    assert sum(after[k]-before[k] for k in ('gray_inputs_dma','gray_inputs_copied')) == len(fixed)+1
    for bad in (vg.ImageBuffer.create(w+2,h,'gray'),vg.ImageBuffer.create(w,h,'rgb')):
        try:
            ive.ncc_many(frame,[fixed[0],bad])
            raise AssertionError("invalid template accepted")
        except ValueError:
            pass
    print('PASS NCC ordered scores and input counters',w,h)
    if w == 640:
        for label,func in [('scalar', lambda:[ive.ncc(frame,t) for t in templates]),
                           ('batch', lambda:ive.ncc_many(frame,fixed))]:
            stamps = []
            for i in range(40):
                start = time.monotonic_ns()
                assert func() == expected
                stamps.append((time.monotonic_ns()-start)*1e-6)
            print('BENCH',label,round(sorted(stamps)[20],3),'ms')
    frame.draw_rectangle(0,0,w//2,h//2,fill=True)
    assert ive.ncc_many(frame,fixed) == [ive.ncc(frame,t) for t in templates]
for fmt in ('nv12', 'nv21'):
    for width in (160, 158):
        raw = bytes([91]) * (width*96) + bytes([43, 178]) * (width*24)
        im = vg.ImageBuffer.from_bytes(raw, width, 96, fmt)
        for yuv in (im, im.to_dma()):
            y, uv = yuv.yuv_planes()
            saved = y.copy()
            assert (uv != 128).any()
            shared = yuv.luma()
            assert yuv.clear_chroma() is yuv
            assert (saved == yuv.luma_view()).all()
            assert (yuv.yuv_planes()[1] == 128).all()
            assert ive.ncc_many(shared, [shared]) == [ive.ncc(shared, shared)]
            print("PASS neutral UV", fmt, width, yuv.is_dma)
try:
    frame.clear_chroma()
    raise AssertionError("GRAY8 accepted for clear_chroma")
except ValueError:
    pass
print('PASS NCC batch')
