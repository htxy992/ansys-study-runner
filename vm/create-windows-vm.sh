#!/usr/bin/env bash
# Create a Windows 11 VM for the study worker on an Arch-based Linux host (KVM/libvirt).
#
#   ./create-windows-vm.sh /path/to/Win11.iso            # defaults: 8 vCPUs, 11 GiB RAM, 120 GiB disk
#   VCPUS=6 RAM_MB=10240 DISK_GB=100 ./create-windows-vm.sh Win11.iso
#   ./create-windows-vm.sh --host-24-7                    # only the laptop settings (lid, sleep)
#
# The VM gets TPM 2.0 and Secure Boot (Windows 11 requirements), starts with the host, and uses
# SATA disk + e1000e network so the Windows installer needs no extra drivers.

set -euo pipefail

NAME="${NAME:-ansys-worker}"
VCPUS="${VCPUS:-8}"
RAM_MB="${RAM_MB:-11264}"
DISK_GB="${DISK_GB:-120}"
DISK_DIR="${DISK_DIR:-/var/lib/libvirt/images}"

host_24_7() {
    echo ">> Laptop settings for 24/7 operation (lid closed = keep running, no suspend)"
    sudo mkdir -p /etc/systemd/logind.conf.d
    printf '[Login]\nHandleLidSwitch=ignore\nHandleLidSwitchExternalPower=ignore\nHandleLidSwitchDocked=ignore\nIdleAction=ignore\n' |
        sudo tee /etc/systemd/logind.conf.d/90-ansys-worker.conf >/dev/null
    sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target >/dev/null
    if command -v powerprofilesctl >/dev/null; then
        powerprofilesctl set performance || true
    fi
    echo "   done (logind picks up the lid setting after a reboot or 'sudo systemctl restart systemd-logind')"
}

if [[ "${1:-}" == "--host-24-7" ]]; then
    host_24_7
    exit 0
fi

ISO="${1:-}"
if [[ -z "$ISO" || ! -f "$ISO" ]]; then
    echo "usage: $0 /path/to/Win11.iso   (Windows 11 Education/Pro ISO; Home is not supported by Ansys)" >&2
    exit 1
fi
ISO="$(realpath "$ISO")"

if ! grep -Eq 'vmx|svm' /proc/cpuinfo; then
    echo "CPU virtualisation (VT-x) is off: enable it in the BIOS first." >&2
    exit 1
fi

echo ">> Installing KVM/libvirt packages"
sudo pacman -S --needed --noconfirm qemu-desktop libvirt virt-install virt-viewer edk2-ovmf swtpm dnsmasq

echo ">> Enabling libvirt"
sudo systemctl enable --now libvirtd.service
sudo usermod -aG libvirt "$USER"
sudo virsh net-autostart default >/dev/null 2>&1 || true
sudo virsh net-start default >/dev/null 2>&1 || true

if sudo virsh dominfo "$NAME" >/dev/null 2>&1; then
    echo "A VM called '$NAME' exists already; remove it with: sudo virsh undefine --nvram --tpm $NAME" >&2
    exit 1
fi

THREADS=2
CORES=$(( VCPUS / THREADS ))
echo ">> Creating VM '$NAME': $VCPUS vCPUs ($CORES cores x $THREADS threads), $((RAM_MB / 1024)) GiB RAM, $DISK_GB GiB disk"
sudo virt-install \
    --name "$NAME" \
    --osinfo win11 \
    --machine q35 \
    --boot uefi,firmware.feature0.name=secure-boot,firmware.feature0.enabled=yes,firmware.feature1.name=enrolled-keys,firmware.feature1.enabled=yes \
    --tpm backend.type=emulator,backend.version=2.0,model=tpm-crb \
    --cpu "host-passthrough,topology.sockets=1,topology.cores=$CORES,topology.threads=$THREADS" \
    --vcpus "$VCPUS" \
    --memory "$RAM_MB" \
    --disk "path=$DISK_DIR/$NAME.qcow2,size=$DISK_GB,format=qcow2,bus=sata,cache=none,discard=unmap" \
    --cdrom "$ISO" \
    --network network=default,model=e1000e \
    --graphics spice \
    --video qxl \
    --sound none \
    --autostart \
    --noautoconsole

host_24_7

cat <<MSG

>> VM created and set to start with the laptop.
   Open the screen:   virt-viewer --connect qemu:///system $NAME   (or virt-manager)
   Install Windows 11, then inside Windows:
     1. Install Ansys Student and start Workbench once by hand (accept the first-run dialogs).
     2. Run vm\\setup-worker.ps1 from the ansys-study-runner repo (as administrator).
   Useful:
     sudo virsh list --all          state of the VM
     sudo virsh shutdown $NAME      clean shutdown
     sudo virsh start $NAME         start again
MSG
