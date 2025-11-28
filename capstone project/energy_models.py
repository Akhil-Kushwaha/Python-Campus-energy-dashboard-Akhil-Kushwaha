# ***********************************************
#  Name = Akhil Kushwaha
#  Roll no = 2501730167
#  course = B.Tech Cse(AI/ML)
# ***********************************************

from typing import List, Dict

class MeterReading:
    """Models a single energy consumption reading."""

    def __init__(self, timestamp, kwh: float):
        """
        :param timestamp: a pandas.Timestamp or datetime for the reading time
        :param kwh: energy consumed in kWh
        """
        self.timestamp = timestamp
        self.kwh = float(kwh)

    def __repr__(self):
        try:
            ts = self.timestamp.strftime('%Y-%m-%d %H:%M')
        except Exception:
            ts = str(self.timestamp)
        return f"MeterReading(Time={ts}, kWh={self.kwh:.2f})"


class Building:
    """Represents a single building and holds its meter readings."""

    def __init__(self, name: str):
        self.name = name
        self.meter_readings: List[MeterReading] = []

    def record_reading(self, reading: MeterReading):
        """Add a MeterReading object to this building."""
        if isinstance(reading, MeterReading):
            self.meter_readings.append(reading)

    def compute_total_usage(self) -> float:
        """Return total kWh for this building."""
        return sum(r.kwh for r in self.meter_readings)

    def build_usage_report(self) -> Dict[str, float]:
        """Return summary report as a dict with consistent keys."""
        readings = [r.kwh for r in self.meter_readings]
        if not readings:
            return {
                "name": self.name,
                "total_kwh": 0.0,
                "mean_kwh": 0.0,
                "min_kwh": 0.0,
                "max_kwh": 0.0,
            }

        total = sum(readings)
        mean = total / len(readings)
        return {
            "name": self.name,
            "total_kwh": total,
            "mean_kwh": mean,
            "min_kwh": min(readings),
            "max_kwh": max(readings),
        }


class BuildingManager:
    """Holds and manages multiple Building objects."""

    def __init__(self):
        self.buildings = {}  # name -> Building

    def register_building(self, building: Building):
        """Register a Building object (by its name)."""
        if isinstance(building, Building) and building.name not in self.buildings:
            self.buildings[building.name] = building

    def fetch_all_reports(self) -> List[Dict]:
        """Return a list of building report dicts."""
        return [b.build_usage_report() for b in self.buildings.values()]
