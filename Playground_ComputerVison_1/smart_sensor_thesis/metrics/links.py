"""
links.py -- Simple model of the node -> central link.

    transfer_ms = fixed latency + bytes * 8 / (bit rate * efficiency)

efficiency covers protocol overhead (frame headers, gaps, CAN stuffing). The numbers
are first-order placeholders: replace them with measurements once the node MCU and its link are chosen.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Link:
    name: str
    bit_rate: float          # bit/s on the wire
    efficiency: float        # useful payload fraction
    latency_ms: float        # fixed per-message latency
    description: str

    def transfer_ms(self, n_bytes):
        return self.latency_ms + n_bytes * 8 / (self.bit_rate * self.efficiency) * 1000

    def bytes_per_frame(self, fps):
        """Largest message that still fits in one frame period."""
        return self.bit_rate * self.efficiency / 8 / fps


LINKS = {
    "can-fd":      Link("can-fd", 5e6, 0.60, 0.2, "CAN FD, 5 Mbit/s data phase"),
    "spi-50":      Link("spi-50", 50e6, 0.90, 0.05, "SPI at 50 MHz (MCU-class link)"),
    "100base-t1":  Link("100base-t1", 100e6, 0.90, 0.05, "Automotive Ethernet 100BASE-T1"),
    "usb2":        Link("usb2", 480e6, 0.70, 0.125, "USB 2.0 high speed"),
    "1000base-t1": Link("1000base-t1", 1e9, 0.90, 0.02, "Automotive Ethernet 1000BASE-T1"),
    "gmsl2":       Link("gmsl2", 6e9, 0.90, 0.01, "GMSL2 serial camera link"),
}


def get_link(name):
    if name not in LINKS:
        raise ValueError(f"unknown link {name!r}, pick one of {list(LINKS)}")
    return LINKS[name]
