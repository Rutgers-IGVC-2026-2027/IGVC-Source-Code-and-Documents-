# Object dictionary sources and scope

The attached `/home/igvc/Downloads/NanoLib-C___User_Manual_V1.4.5.pdf`
documents **NanoLib 1.4.3**. Its sections 8.1 and 8.22 define the transport
read/write API and `OdIndex`; it is not a controller register catalog.

Register addresses, widths, access, feedback mapping, drive states, and units use
Nanotec's [C5-E CANopen/USB technical manual 3.1.0, FIR-v2039](https://www.nanotec.com/fileadmin/files/Handbuecher/Handbuecher_Archiv/Steuerungen/C5-E/fir-v2039/C5E_CANopen_USB_Technical-Manual_V3.1.0.pdf).
This manual covers the C5-E-1-09 / C5-E-2-09 family. A reference copy and extracted
text are in the ignored workspace `.work/` directory. Verify a different drive
firmware against its matching manual before extending this subset.

`c5e_objects.hpp` implements the registers needed by the existing connection,
encoder, and Hall/encoder velocity tests, plus the wheel hardware interface.
It deliberately does not claim to implement the entire controller catalog.

| Registers | Purpose | Manual pages |
| --- | --- | --- |
| 1018:4, 100A, 1001 | Permanent identity, firmware, errors | Chapter 10 |
| 6040, 6041, 6060, 6061 | CiA 402 state and mode | 54–58; Chapter 10 |
| 6063:0 | Read-only internal position in signed 32-bit increments | 361–362 |
| 6064, 606B, 606C, 60FF | Selected position, demand, actual and target velocity | Chapter 10 |
| 3203, 3204 | Feedback selection and mapping | 289–292 |
| 60E4, 60E5 | Per-feedback position/velocity in configured user units | 399–400 |
| 60E6, 60EB, 60E8, 60ED | Per-feedback physical resolution and gearing | 401–406 |
| 608F, 6091, 6096, 6097, 60A8, 60A9 | Encoder resolution, ratios, unit conversion | 60–63; 379–392 |

Numeric reads explicitly decode signed 8/16/32-bit objects, even when the SDK
returns a zero-extended integer. Numeric writes check access, range, and width.
Array subindex zero is an unsigned 8-bit count; element descriptors use their
documented types. Feedback channels are 1-based.

The encoder test reads 6063 once per controller per sample. It reports counts
as unavailable when the selected position resolution (608F) has a zero
numerator or denominator. Positions in 6064 and 60E4 use **user units**.
The ROS driver supports configured angular position units and encoder increments,
including the SI decimal exponent. Unsupported linear or dimensionless position
units cause configuration to fail. Velocity must be RPM; internal drive/feedback
ratios and velocity/acceleration factors must be 1:1. Physical motor-to-wheel
gearing is applied separately through each joint's `gear_ratio` parameter.

The driver uses Profile Velocity (mode 3 / target 60FF), matching the previous
velocity test. It does not substitute Velocity mode 2 / target 6042. Drive faults
are reported without automatic reset. Persistent tuning and feedback configuration
remain in Plug & Drive; the software does not save parameters to flash.
