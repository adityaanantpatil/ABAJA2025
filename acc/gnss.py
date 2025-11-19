import serial


def parse_gga(sentence: str):
    """Extracts fix status and coordinates from GGA sentence"""
    parts = sentence.split(",")
    if len(parts) < 15:
        return None
    fix_status = parts[6]  # 0 = no fix, 1 = GPS fix, 2 = DGPS fix
    lat = parts[2]
    lat_dir = parts[3]
    lon = parts[4]
    lon_dir = parts[5]
    return fix_status, lat, lat_dir, lon, lon_dir


def parse_rmc(sentence: str):
    """Extracts speed over ground from RMC sentence"""
    parts = sentence.split(",")
    if len(parts) < 8:
        return None

    # parts[7] contains speed over ground in knots
    speed_knots = parts[7]
    try:
        speed_knots_val = float(speed_knots) if speed_knots else 0.0
        # Convert knots to km/h (1 knot = 1.852 km/h)
        speed_kmh = speed_knots_val * 1.852
        return speed_kmh
    except ValueError:
        return 0.0


def main(acc_system=None):
    port = "/dev/ttyTHS1"
    baud = 115200

    with serial.Serial(port, baud, timeout=1) as ser:
        print(f"Listening on {port} at {baud} baud...")

        while True:
            line = ser.readline().decode(errors="ignore").strip()

            if line.startswith("$GNGGA"):
                result = parse_gga(line)
                if result:
                    fix, lat, lat_dir, lon, lon_dir = result
                    print(f"GGA: fix={fix}, lat={lat}{lat_dir}, lon={lon}{lon_dir}")

            elif line.startswith("$GNRMC"):
                # Extract speed and update ACC system
                speed_kmh = parse_rmc(line)
                if speed_kmh is not None and acc_system:
                    acc_system.update_speed(speed_kmh)
                    print(f"RMC: Vehicle speed updated to {speed_kmh:.1f} km/h")
                else:
                    print("RMC:", line)


if __name__ == "__main__":
    main()
