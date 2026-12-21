# Running the worker in a Windows VM on Linux

Ansys Student runs on Windows only. On a Linux laptop the worker runs in a Windows 11 VM (KVM/libvirt), so the laptop stays on Linux and the VM computes around the clock.

Costs about 5–10 % CPU speed compared to native Windows. The GPU stays with Linux (passing a laptop GPU through to a VM is rarely possible), so the VM computes on the CPU, which is what matters for meshes under the Student limit anyway.

## 1. Windows ISO

Windows 11 **Education** (free for students via Azure Dev Tools for Teaching, sign in with the university address) or Pro. Home is not supported by Ansys.

## 2. VM (on the Linux host, Arch/CachyOS)

```bash
git clone https://github.com/htxy992/ansys-study-runner
cd ansys-study-runner/vm
./create-windows-vm.sh ~/Downloads/Win11_Education.iso      # 8 vCPUs, 11 GiB RAM, 120 GiB disk
virt-viewer --connect qemu:///system ansys-worker           # install Windows in this window
```

Other sizes: `VCPUS=6 RAM_MB=10240 DISK_GB=100 ./create-windows-vm.sh <iso>`. With 16 GB in the laptop, 11 GiB for the VM leaves enough for Linux. Ansys Student needs about 50 GB of disk.

The script also sets the laptop up for 24/7 operation: closing the lid does nothing, suspend and hibernate are disabled, power profile "performance". Only those settings: `./create-windows-vm.sh --host-24-7`.

## 3. Inside Windows

1. Install Ansys Student, start Workbench once by hand and accept the first-run dialogs.
2. Administrator PowerShell:
   ```powershell
   Set-ExecutionPolicy -Scope Process Bypass
   irm https://raw.githubusercontent.com/htxy992/ansys-study-runner/main/vm/setup-worker.ps1 -OutFile setup-worker.ps1
   .\setup-worker.ps1
   ```
   It asks for the Supabase secret key (hidden input).
3. Run `Autologon` once (installed by the script) so Windows logs in after a restart, then restart the VM.

From then on the VM starts with the laptop, logs in, and the worker starts by itself, pulls the latest code and works through the queue. Progress: Supabase dashboard. Logs: `C:\ansys-study\logs`.

## Day to day

```bash
sudo virsh list --all                 # is the VM running?
sudo virsh shutdown ansys-worker      # clean shutdown (the worker resumes where it stopped)
sudo virsh start ansys-worker
```

A run that was cut off by a shutdown goes back into the queue after `timeout_min + 30` minutes.
