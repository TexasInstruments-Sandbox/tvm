# Deploying and Checking the Firmware

A compiled `lib0.out` runs inside `c7x_compute`, the firmware on the C7x DSP.
The firmware loads modules at run time with its dynamic loader (DLOAD), so a
new model needs no firmware change, and the Arm-side runtime library
(`libc7x_arm_runtime.so`) talks to it over RPMessage IPC and shared DDR. Both
have to be on the board, from the same build, before you can run a model. See
[Firmware Architecture](../contributor-guide/firmware/architecture.md) for how
the firmware and the Arm client work.

To build the firmware and the Arm client, see [Building with
`build_tvm.sh`](build-script.md) (any board) or [Building and Validating with
Docker](docker-build.md) (BeagleY-AI).

## Deploying

How the firmware and the Arm client get onto the board depends on the board:

| Board | Deploy with |
| ----- | ----------- |
| BeagleY-AI | The `tvm-ti-c7x-inference` `.deb`, which installs the firmware, the `c7x_compute` CLI and the runtime library under `/usr`. See [Deploying without the test run](beagley-ai-setup.md#deploying-without-the-test-run) |
| AM67A, AM62D | `build_tvm.sh --firmware --evm-host <board>`, or the two scripts below. They copy the firmware to `/lib/firmware` and the CLI and runtime library to `/usr/local` |

The firmware lands at `/lib/firmware/j722s-c71_0-fw` (AM67A, BeagleY-AI) or
`/lib/firmware/am62d-c71_0-fw` (AM62D). Deploying only copies it: **reboot the
board** so remoteproc loads the new image.

To deploy a firmware and Arm client you built, from the source tree on the dev
host:

```bash
cd src/runtime/ti_dsp/firmware/c7x
./deploy-c7x.sh --board <board> dsp/build-<suffix>/c7x_compute.out   # copy the firmware
(cd arm && ./build.sh --board <board> deploy)                         # copy the CLI and library
ssh root@<board-host> reboot                                          # load the new firmware
```

`<board>` is `j722s`, `beagley-ai` or `am62d`. The scripts reach the board as
`root@<board-host>`, where the host comes from `--board`: `beagley-ai` for
`beagley-ai`, `am62d` for `am62d`, and `am67a` for `j722s`. Add an SSH-config
alias if your board answers to a different name, or pass `--host <name|ip>`
to `deploy-c7x.sh`.

!!! note "BeagleY-AI: use the `.deb`"
    The scripts above are for iterating on firmware from a source build. On a
    BeagleY-AI board that has the `.deb` installed, they leave a second CLI and
    library in `/usr/local`, which come first on `PATH` and in the loader's
    search. Reinstalling the `.deb` removes them.

## Checking the board

On the board, as root:

```bash
c7x_compute ping      # version and uptime
c7x_compute status    # version, uptime, and completed/failed job counts
c7x_compute trace     # the firmware's DebugP trace buffer
```

On AM67A and AM62D the CLI is in `/usr/local/bin`, which a non-interactive
`ssh` shell doesn't search, so give the full path when checking from the dev
host:

```bash
ssh root@beagley-ai c7x_compute ping
ssh root@am67a /usr/local/bin/c7x_compute ping
```

A healthy board answers with the firmware's service version, for example
`Version: 6.0.0`, and an uptime that restarts from zero after each reboot.
`status` also counts jobs; a growing `Jobs failed` count means models are
failing on the DSP.

From the dev host, `./deploy-c7x.sh --board <board> --status` shows the
remoteproc state, and `--trace` shows the trace buffer (also after a deploy:
`./deploy-c7x.sh --board <board> <firmware.out> --trace`).

## Troubleshooting

### "Protocol mismatch: firmware is vX, this client speaks vY"

The firmware and the Arm client come from different builds. Deploy both from
the same build (or reinstall the `.deb` on BeagleY-AI) and reboot.

### "Failed to open DMA heap" or "DMA heap alloc failed"

The client allocates its shared buffers from a DMA heap carved out by the
device tree: `/dev/dma_heap/carveout_vision_apps_shared-memories` on J722S
boards, `carveout_edgeai_shared-memories` on AM62D. If the heap is missing, the
board is not booted with the overlay that defines it; on BeagleY-AI, see
[Enable the vision-apps memory
map](beagley-ai-setup.md#4-enable-the-vision-apps-memory-map). Run as root.

### "Failed to find remoteproc for 7e000000.dsp"

The C7x remoteproc is not there or not running.

1. Check the DSP is running: `cat /sys/class/remoteproc/remoteproc*/state`
2. Find which remoteproc is the C7x: `ls -l /sys/class/remoteproc/remoteproc*/device | grep 7e000000`
3. Check that the RPMessage channel exists: `ls /sys/class/rpmsg/rpmsg_ctrl*`

`dmesg` showing `Direct firmware load ... failed with error -2` means the
firmware file is missing from `/lib/firmware`; deploy it and reboot.

### "Response timeout"

The firmware stopped answering.

1. Check the DSP trace: `c7x_compute trace`, or `cat /sys/kernel/debug/remoteproc/remoteproc*/trace0`
2. It should show "Service loop started, endpoint 20" and "Announced rpmsg_chrdev"

A model whose code crashes the DSP also ends in a timeout; see the next entry.

### A model fails to load, or the DSP stops during inference

The module calls a function the firmware doesn't export. DLOAD does not reject
an unresolved call: the DSP jumps to address 0 at inference and stops, so the
call times out. The usual cause is a model compiled for TIDL's standalone
kernels running on firmware built without them, the BeagleY-AI default.
Compile with `-tidl-kernels=0` (`compile_model` does by default; see [Firmware
manifest check](compile-model.md#firmware-manifest-check)), or deploy firmware
built with the kernels.

`c7x_compute trace | grep DLOAD` shows load errors.

### "remoteproc stop" times out

The firmware must send `SHUTDOWN_ACK` before remoteproc tears down IPC, and
firmware older than the clean-shutdown support doesn't. Reboot, and deploy
current firmware.

### Repeated runs fail with DMA-BUF errors

Reboot the board. If it keeps happening, the client is leaking DMA-BUF
attachments; see [Firmware
Architecture](../contributor-guide/firmware/architecture.md#per-buffer-dmabufs).

## Recovery

If the C7x stops responding:

1. **Restart the DSP**: `./deploy-c7x.sh --board <board> --stop && ./deploy-c7x.sh --board <board> --start`
2. **Reboot the board**: `ssh root@<board-host> reboot`
3. **Power cycle** the board.

Never run two inference sessions against the same board at once; that can
exhaust the DMA-BUFs and hang the firmware until a reboot.
