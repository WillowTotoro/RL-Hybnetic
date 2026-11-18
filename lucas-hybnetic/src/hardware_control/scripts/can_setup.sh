#!/usr/bin/env bash
# Set up HybNetic CAN interfaces.
# Run once before launching: sudo bash can_setup.sh
#
# restart-ms 200: kernel auto-recovers from bus-off after 200 ms.
# Without this, a coil-switch transient that pushes the CAN controller
# into bus-off state requires "ip link set canX down && up" to recover.

set -e

setup_can() {
    local iface="$1"
    echo "Setting up ${iface}..."
    ip link set "${iface}" down 2>/dev/null || true
    # Try with restart-ms 200 first; not all gs_usb firmwares support it.
    if ip link set "${iface}" up type can bitrate 500000 restart-ms 200 2>/dev/null; then
        echo "  restart-ms 200 enabled (auto bus-off recovery active)"
    else
        ip link set "${iface}" up type can bitrate 500000
        echo "  restart-ms not supported — bus-off requires manual 'ip link set ${iface} up'"
    fi
    ip link set "${iface}" txqueuelen 10
}

setup_can can0   # coil driver (AMC DigiFlex, node 6)
setup_can can1   # motor drives (EL6-CAN, nodes 2–5)

echo ""
echo "CAN interfaces ready:"
ip -details link show can0 | grep -E 'state|restart-ms|bitrate'
ip -details link show can1 | grep -E 'state|restart-ms|bitrate'
