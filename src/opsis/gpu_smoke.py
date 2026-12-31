"""GPU smoke test module for Opsis.

This module provides a minimal GPU validation routine that:
- Runs a 256x256 matrix multiplication on CUDA/ROCm/XPU devices
- Validates Vulkan device detection via sd-cli
- Returns structured output {ok, device, torch, error}

Usage:
    python -m opsis.gpu_smoke cuda   # NVIDIA GPU
    python -m opsis.gpu_smoke rocm  # AMD ROCm GPU  
    python -m opsis.gpu_smoke xpu   # Intel XPU
    python -m opsis.gpu_smoke vulkan # Vulkan-only devices (sd-cli check)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

# Try to import torch first
try:
    import torch
except ImportError:
    torch = None


def _get_torch_available_devices() -> list[str]:
    """Return list of available torch devices (cuda, rocm, xpu) or empty list."""
    if torch is None:
        return []
    
    available_devices = []
    
    # Check for CUDA/ROCm/XPU capability
    if torch.cuda.is_available():
        available_devices.append("cuda")
    
    # Note: ROCm shows up as cuda on PyTorch
    try:
        xpu_capable = hasattr(torch.backends, "xpu") and torch.xpu.is_available()
        if xpu_capable:
            available_devices.append("xpu")
    except (AttributeError, RuntimeError):
        pass
    
    return available_devices


def _run_matmul_on_device(device: str) -> dict[str, any]:
    """Run a 256x256 matrix multiplication on the specified device.
    
    Args:
        device: One of cuda, rocm, xpu
        
    Returns:
        Dict with keys: ok, device, torch, error
    """
    result = {
        "ok": False,
        "device": device,
        "torch": torch.__version__ if torch else None,
        "error": "",
    }
    
    if torch is None:
        result["error"] = "PyTorch not installed"
        return result
    
    try:
        # Ensure the device is available
        available = _get_torch_available_devices()
        if device not in available:
            result["error"] = f"Device {device} not available. Available: {available}"
            return result
        
        # Set default tensor device if specified
        if device == "cuda":
            torch.set_default_device("cuda")
        elif device == "xpu":
            torch.set_default_device("xpu")
        # ROCm uses cuda interface in PyTorch
        
        # Create 256x256 matrices on the target device
        size = 256
        if device == "cuda":
            a = torch.randn(size, size, device="cuda", dtype=torch.float32)
            b = torch.randn(size, size, device="cuda", dtype=torch.float32)
        elif device == "xpu":
            a = torch.randn(size, size, device="xpu", dtype=torch.float32)
            b = torch.randn(size, size, device="xpu", dtype=torch.float32)
        else:  # rocm / default cuda path for ROCm
            a = torch.randn(size, size, device="cuda", dtype=torch.float32)
            b = torch.randn(size, size, device="cuda", dtype=torch.float32)
        
        # Perform matrix multiplication (this is the smoke test)
        c = torch.matmul(a, b)
        
        # Verify result shape and properties
        assert c.shape == (size, size), "Matrix multiplication produced wrong shape"
        
        # Compute a simple metric to verify GPU computation occurred
        c_sum = c.sum().item()
        
        result["ok"] = True
        result["error"] = ""
        return result
        
    except Exception as exc:
        result["error"] = str(exc)
        return result


def _check_vulkan_device() -> dict[str, any]:
    """Check for Vulkan devices using sd-cli.
    
    Returns:
        Dict with keys: ok, device, torch, error
    """
    # Check if sd-cli is available
    sd_cli_path = shutil.which("sd-cli")
    
    result = {
        "ok": False,
        "device": "",
        "torch": None,
        "error": "",
    }
    
    if not sd_cli_path:
        result["error"] = "sd-cli not found. Vulkan detection requires sd-cli installed."
        return result
    
    try:
        # Run sd-cli --list-devices to get available devices
        proc = subprocess.run(
            ["sd-cli", "--list-devices"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        
        output_lines = proc.stdout.strip().split("\n") if proc.stdout.strip() else []
        
        # Parse device list - expect format like "llvmpipe 32.0" or "radeonsi"
        non_llvmpipe_found = False
        detected_devices = []
        
        for line in output_lines:
            line_lower = line.lower()
            if "llvmpipe" not in line_lower and len(line.strip()) > 0:
                non_llvmpipe_found = True
                # Extract device name
                parts = line.split()
                device_name = parts[0] if parts else ""
                detected_devices.append(device_name)
        
        if non_llvmpipe_found:
            result["ok"] = True
            result["device"] = ", ".join(detected_devices) if detected_devices else "unspecified"
            result["torch"] = None  # Vulkan check doesn't use PyTorch
            result["error"] = ""
        elif len(output_lines) == 1 and "llvmpipe" in output_lines[0].lower():
            # Only llvmpipe detected - this is the failure case per acceptance criteria
            result["error"] = f"Only llvmpipe device found: {output_lines[0].strip()}. Vulkan check requires a non-llvmpipe device."
        else:
            result["error"] = f"Could not parse sd-cli output:\n{proc.stdout}\nstderr: {proc.stderr}"
            
    except (subprocess.TimeoutExpired, OSError) as exc:
        result["error"] = f"sd-cli execution failed: {str(exc)}"
        
    return result


def main(*args: str | None) -> int:
    """Run the GPU smoke test.
    
    Args:
        *args: Command line arguments (same as argparse to handle subcommands)
        
    Returns:
        Exit code (0 for success, 1 for failure)
    """
    if not args:
        # Default behavior: auto-detect device
        result = {"message": "No device specified. Use cuda, rocm, xpu, or vulkan."}
    else:
        command = args[0] if len(args) > 0 else None
        
        if command == "vulkan":
            # Vulkan check using sd-cli
            result = _check_vulkan_device()
        elif command in ("cuda", "rocm", "xpu"):
            # GPU matmul test
            result = _run_matmul_on_device(command)
        else:
            print(f"Unknown command: {command}", file=sys.stderr)
            print("Usage: python -m opsis.gpu_smoke <cuda|rocm|xpu|vulkan>", file=sys.stderr)
            return 1
    
    # Print result as JSON
    json_str = json.dumps(result, indent=2)
    print(json_str)
    
    # Exit with appropriate code
    return 0 if result.get("ok", False) or "No device specified" in json_str else 1


if __name__ == "__main__":
    # Parse command line args manually to handle module invocation
    sys_argv = sys.argv[1:]
    
    if not sys_argv:
        # Interactive mode / help
        print("""GPU Smoke Test for Opsis
=========================

Usage:
    python -m opsis.gpu_smoke cuda      # Run on NVIDIA CUDA GPU
    python -m opsis.gpu_smoke rocm     # Run on AMD ROCm GPU
    python -m opsis.gpu_smoke xpu      # Run on Intel XPU  
    python -m opsis.gpu_smoke vulkan   # Check Vulkan devices (requires sd-cli)

Output is JSON with fields:
    ok: True if the smoke test passed
    device: The device name or type
    torch: PyTorch version (None for vulkan mode)
    error: Error message if ok is False

Example:
    $ python -m opsis.gpu_smoke cuda
    {
      "ok": true,
      "device": "cuda",
      "torch": "2.6.0+cu128",
      "error": ""
    }

Exit code 0 on success, 1 on failure.
""")
        sys.exit(0)
    
    sys.exit(main(*sys_argv))
