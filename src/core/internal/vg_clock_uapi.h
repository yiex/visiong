/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
#ifndef VISIONG_CLOCK_UAPI_H
#define VISIONG_CLOCK_UAPI_H
#include <linux/ioctl.h>
#include <linux/types.h>

/* RV1106 DMA-heap RKNPU extension. Close the final fd to roll back.
 * Rates are in Hz. 'measured' is the hardware oscillator count, zero
 * for a non-PVT source. 0xff identifies a fixed, untrimmed mux choice. */
#define VG_CLOCK_CAP 64
#define VG_FIXED 255
struct vg_clock_info {
	__u32 version;
	__u32 rate;
	__u32 count;
	__u32 rates[VG_CLOCK_CAP];
	__u32 measured;
	__u32 scanned;
	__u8 trims[VG_CLOCK_CAP];
};

#define VG_CLOCK_INFO   _IOR('V', 0x71, struct vg_clock_info)
#define VG_CLOCK_CLAIM  _IO('V', 0x72)
#define VG_CLOCK_TRY    _IOW('V', 0x73, __u32)
#define VG_CLOCK_COMMIT _IOW('V', 0x74, __u32)
#define VG_CLOCK_SCAN   _IO('V', 0x75)
#endif
