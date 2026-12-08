# Setting Up the BeagleY-AI Board

Deploying to a BeagleY-AI board, with either build flow, and every
`c7x_dload` run need a board you can reach as
`root@beagley-ai` over SSH, running the BeagleBoard vendor kernel with the
memory carveouts the firmware uses. These steps set one up from the official
Armbian image. They were tested with Armbian 26.11.3 Minimal (Debian 13
trixie, kernel `6.12.49-vendor-k3-beagle`); newer images from
<https://armbian.com/boards/beagley-ai> have not been tried.

You need a microSD card of 8 GB or more, a card reader on the dev host, and
an Ethernet connection for the board.

## 1. Download and flash the image

On the dev host:

```bash
curl -LO https://dl.armbian.com/beagley-ai/archive/Armbian_26.11.3_Beagley-ai_trixie_vendor_6.12.49_minimal.img.xz
curl -LO https://dl.armbian.com/beagley-ai/archive/Armbian_26.11.3_Beagley-ai_trixie_vendor_6.12.49_minimal.img.xz.sha
sha256sum -c Armbian_26.11.3_Beagley-ai_trixie_vendor_6.12.49_minimal.img.xz.sha
```

Find the card's device name. It is the removable disk whose size matches
the card, for example `sda`:

```bash
lsblk -o NAME,SIZE,TRAN,MODEL
```

Write the image to it, replacing `/dev/sdX` with that device. This erases
the card, and writing to the wrong device erases that disk instead:

```bash
xz -dc Armbian_26.11.3_Beagley-ai_trixie_vendor_6.12.49_minimal.img.xz | \
    sudo dd of=/dev/sdX bs=4M conv=fsync status=progress
```

[Armbian Imager](https://imager.armbian.com) or balenaEtcher can write the
image instead.

## 2. First boot and login

Put the card in the board, connect Ethernet, and power it on. The board
gets its address from DHCP; find it in your router's list of DHCP clients
(the hostname is `beagley-ai`). You can also log in on the board directly
and run `ip addr`; the [BeagleY-AI Quick
Start](https://docs.beagleboard.org/boards/beagley/ai/02-quick-start.html)
covers the ways to connect. Reserving that address for the board in the
router keeps it from changing.

Log in as root with the default password `1234`:

```bash
ssh root@<board-ip>
```

Armbian then runs its first-login setup: it asks for a new root password,
creates a user account (required, but not used by anything here), and sets
the locale and time zone. Every step below runs as root, as do the deploy
scripts and tests.

## 3. SSH key and host alias

The scripts and tests reach the board as `root@beagley-ai`. On the dev
host, install your SSH key for root:

```bash
ssh-copy-id root@<board-ip>
```

and add to `~/.ssh/config`:

```
Host beagley-ai
    HostName <board-ip>
    User root
```

Check that `ssh beagley-ai uname -r` logs in without a password and prints
`6.12.49-vendor-k3-beagle`.

## 4. Enable the vision-apps memory map

The firmware and the Arm client use a 512 MB shared-memory carveout at
`0x8a0000000` and a C7x DDR region at `0x880000000`. The device tree overlay
`k3-j722s-edgeai-apps.dtbo`, which ships in the image, defines both; it is
not enabled by default. On the board:

```bash
cp /boot/uEnv.txt /boot/uEnv.txt.orig
printf '%s\n' 'dorprocboot=0' 'name_overlays=ti/k3-j722s-edgeai-apps.dtbo' >> /boot/uEnv.txt
reboot
```

After the reboot, the carveout's DMA heap exists:

```bash
ssh beagley-ai ls /dev/dma_heap/
# carveout_vision_apps_shared-memories  linux-cma-buffers@8c0000000  system
```

Without it, `c7x_compute` cannot allocate its shared buffers. Until the
firmware is deployed, the C7x remoteproc stays offline, and `dmesg` logs
`Direct firmware load ... failed with error -2` for the cores that have no
firmware; both are expected.

## 5. Refresh the package index

The board runtime is a `.deb` that depends on `python3-numpy`, which apt
installs with it. Make sure apt can fetch it; on the board:

```bash
apt-get update
```

A later `apt-get install` can end with `E: Packages were downgraded and -y
was used without --allow-downgrades`. When it follows a successful install,
it comes from Armbian's own update check, which apt runs afterwards, and can
be ignored. If apt refuses to install `tvm-ti-c7x-inference` itself with
this message, the package you are installing is older than the one on the
board; remove the old one first (`apt-get remove tvm-ti-c7x-inference`).

The board is now ready. With the [Docker flow](docker-build.md), step 3,
`validate_all.sh`, deploys the firmware and validates it; on a board set up
this way, it passes all 79 quantized model tests and runs both examples. With
[`build_tvm.sh`](build-script.md#23-running-builds), `--aarch64 --evm-host
beagley-ai` copies the board `.deb` for you to install as below.

## Deploying without the test run

`validate_all.sh` deploys and then runs the examples and the quantized test
suite. To deploy only, install the `.deb` that `build_all.sh --wheels` or
`build_tvm.sh --board beagley-ai --aarch64` writes to
`packaging/ti_dsp/staging-deb/dist/`:

```bash
scp packaging/ti_dsp/staging-deb/dist/tvm-ti-c7x-inference_*_arm64.deb beagley-ai:/tmp/
ssh beagley-ai 'apt-get install -y /tmp/tvm-ti-c7x-inference_*_arm64.deb && reboot'
```

The package installs the firmware to `/lib/firmware/j722s-c71_0-fw`,
`c7x_compute` to `/usr/bin`, `libc7x_arm_runtime.so` to
`/usr/lib/aarch64-linux-gnu`, its header to `/usr/include/c7x` and the
Python API to `/usr/lib/python3/dist-packages`; the reboot starts the new
firmware. `apt-get remove tvm-ti-c7x-inference` removes every file it
installed. Then check that the firmware came up: see [Confirming the board is
alive](getting-started.md#confirming-the-board-is-alive).
