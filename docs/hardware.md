# Hardware: phase 0 results

Measured on 2026-12-29 unless marked otherwise. Raw files are in `bench/phase0/`.
Other programs of the user kept 1 to 7 cores busy, so bandwidth numbers are lower bounds.

**Current hardware: 224 GB, channel A one module short.** The user decided on 2026-12-29 to treat this as given. Every result in this
repository was measured in this state (column `ram` in `bench/results.csv`).

## Summary: what differs from the brief

| Brief | Found |
|---|---|
| 256 GB RAM | 224 GB in 7 of 8 slots (Linux: 220 GiB). Slot `P0 CHANNEL A / DIMM 1` is empty |
| Quad channel, speed unknown | DDR4-2400, theoretical 76.8 GB/s. The modules (Kingston KF3200C16D4/32GX) are sold as 3200 |
| About 60 GB/s | 37 to 45 GB/s from the two memory dies, 41 from all four |
| 32 cores | 31 usable: CPUs 22 and 54 (one core of node 1) are reserved for NVIDIA interrupts by `40-nvidia-irq.conf` |
| PCIe upload about 13 GB/s | 11.8 GB/s from pinned memory, 2.6 to 4.2 GB/s from normal memory |

## System

- Threadripper 2990WX, microcode 0x800820d, governor `performance`, boost on
- ASRock X399 Taichi, BIOS P4.03
- Gentoo, kernel 7.3.10-cachyos-dist, GCC 16.2.1, Clang 23.1.8, glslc and Vulkan loader 1.4.370
- Mesa 26.3.2 (RADV VEGA10). A GTX 960 drives the two active monitors, so the desktop does not need the Vega
- Storage: the model is on the NVMe disk (WD SN550, btrfs)

## CPU and NUMA

Nodes 0 and 2 have memory (96 and 128 GB). Nodes 1 and 3 have none. Each die has two 4-core groups with 8 MB of L3.

| Threads on | Memory on | Bandwidth | Latency |
|---|---|---|---|
| node 0 | node 0 | 16.0 GB/s (23.6 in an earlier run) | 114 ns |
| node 0 | node 2 | | 170 ns |
| node 2 | node 2 | 33.0 GB/s | 114 ns |
| node 2 | node 0 | 14.4 GB/s | 180 ns |
| node 1 | node 0 / node 2 | 16.7 / 18.3 GB/s | 195 / 171 ns |
| node 3 | node 0 / node 2 | 16.1 / 16.7 GB/s | 242 / 200 ns |
| nodes 0 and 2, 16 cores | interleaved | 37.1 GB/s (44.8 in an earlier run) | |
| nodes 0 and 2, 8 cores | interleaved | 36.1 GB/s | |
| all four, 31 cores | interleaved | 41.4 GB/s | |
| nodes 0 and 2, 32 threads (SMT) | interleaved | 34.8 GB/s | |

**Part of node 0 runs on one channel.** Read in 1 GiB pieces, the first 51 of 72 GiB on node 0 reach about 23 GB/s and the
last 21 about 17 GB/s. Node 2 shows no such step. One DDR4-2400 channel peaks at 19.2 GB/s. The kernel lists node 0 as
separate ranges of 64 GB and 32 GB, which fits: the DIMM without a partner cannot be interleaved.
By that layout the slow part is the physical range 0x1080000000 to 0x187fffffff (66 to 98 GiB), the last 32 GiB of node 0.

**Pinned memory always lands on node 2**, whichever CPU allocates it. The amdgpu driver takes the pages from the node the
card is attached to, and `numactl --interleave` has no effect on them. The CPU then reads them over two channels only.

## GPU

- PCIe 3.0 x16 confirmed (8.0 GT/s under load). No resizable BAR (256 MB)
- Upload: 11.8 GB/s pinned in large pieces, 10.8 GB/s in 1.6 MiB pieces (one expert tensor)
- Upload from normal memory: 4.2 GB/s in large pieces, 2.6 GB/s in 1.6 MiB pieces
- 4 KiB upload and wait: 48 us. 4 KiB readback: 82 us
- 165 W power limit

| Vulkan feature | |
|---|---|
| `shaderInt64`, `bufferDeviceAddress` | yes, needed by #34984 and #34968 |
| `shaderFloat16`, 16-bit and 8-bit storage | yes |
| `maxMemoryAllocationSize` | 4 GiB - 4 bytes |
| Integer dot product | exposed, but not accelerated |
| Cooperative matrices, transfer-only queue | no |
| Compute queues | 4 besides the graphics queue |

The driver gives a compute job 2,000 ms before it resets the card (`lockup_timeout` default of this kernel).

## GPU faults before this project

The kernel log (since 17 November) has page faults of the Vega on 14, 22 and 28 December 2026, all from `strata-poly`,
a ROCm program. The last one ended in a GPU reset with VRAM lost; the PC kept running. The author of Tensor Vega reports
similar hangs on the same card model, also with a ROCm program.

## Memory and machine-check errors (kernel log since 3 December 2026)

- No machine-check event in any boot. This proves little: the RAM has no ECC, so the kernel cannot see a flipped bit in it.
- **20 December, 14:16 to 14:56: clear signs of corruption.** Five btrfs checksum failures, two general protection faults (Firefox, sway)
  and a kernel page fault at `ffffffffbd0746f8`, where the register value gives `ffffffffb90746f8`: one flipped bit (bit 26).
  They began 23 seconds after a boot that followed a restart into the BIOS setup (14:13), and none came after the boot at 15:23. This fits a BIOS setting that was
  tried and taken back. The log does not say which one.
- `/dev/sda` (Samsung 870 EVO 2TB) had read errors on 25 December. It does not hold the model.

## After the reboot of 29 December, 19:28

- XMP is off in the BIOS. The RAM runs at 2400 MT/s, the same as before, so earlier results stay comparable. Still 7 of 8 modules, 224 GB.
- Memory test without root (`bench/memtest.c`): 44 GiB on node 0 and 60 GiB on node 2, 4 rounds of 5 patterns, 0 errors.
- The Vega is now `card2`, the GTX 960 is `card1`.
- **`/dev/sda` (Samsung 870 EVO 2TB, `/mnt/SamsungSSD`) has unreadable sectors.** Thousands of error lines since the reboot, always the same places,
  for example sector 102247408. It does not hold the model.

## What the Vega can do (measured 30 December)

- A shader reads VRAM with up to 330 GB/s from one large buffer, 130 to 190 GB/s in pieces of 8 to 32 MiB (`bench/vk_read_bw.cpp`).
- All weights that a token needs on the GPU are 4.4 GB, so at least 13.4 ms per token. The large products already run at that speed.
- A shader does not see what the CPU writes to normal shared memory while it runs. It does in memory with `DEVICE_COHERENT_AMD`, within 4 us
  (`bench/vk_wait`).
- After a large buffer is freed, the driver needs up to 50 ms to release the memory. A new buffer that does not fit until then goes to system
  memory and stays there. This was the reason for the slow first prompts.
- During generation the core climbs to 1,500 to 1,560 of 1,590 MHz within about 30 tokens. The card is then at its power limit of 165 W.
- While it reads a prompt it is at the power limit too, and the memory clock is at 167 MHz for 55% of the time (`docs/ideas-neon.md`).

