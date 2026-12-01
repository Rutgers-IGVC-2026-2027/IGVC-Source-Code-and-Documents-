"""Associate unordered endpoint pairs from the recent onboard ground track."""
from collections import deque
import math


class PairAssignment:
    arrival_radius = 0.86
    acquisition_range = 7.5

    def __init__(self, pairs):
        if set(pairs) != {"endpoints", "inner"} or any(len(group) != 2 for group in pairs.values()):
            raise ValueError("expected endpoint and interior pairs")
        points = [tuple(point) for group in pairs.values() for point in group]
        if len(set(points)) != 4 or any(len(p) != 2 or not all(map(math.isfinite, p)) for p in points):
            raise ValueError("expected four distinct finite ENU points")
        self.ends = sorted(map(tuple, pairs["endpoints"]))
        self.inner = sorted(map(tuple, pairs["inner"]))
        self.history = deque()
        self.ordered = None
        self.events = []
        self.status = dict(state="waiting_for_directed_approach", assigned=False, stop=False)
        self.fix_stamp = None

    def update(self, t, pose, p, *, gps_stamp, gps_xy=None, **unused):
        # Position already fuses raw GNSS, wheel speed, and IMU direction.
        self.fix_stamp = None
        if gps_xy is None or not all(math.isfinite(x) for x in (t, gps_stamp, *gps_xy, *pose[:2])) or not -.04 <= t-gps_stamp <= .25:
            return self.status
        if self.history:
            previous = self.history[-1][0]
            if gps_stamp < previous or gps_stamp-previous > .5:
                self.history.clear()
            elif gps_stamp == previous:
                return self.status
        self.fix_stamp = gps_stamp
        xy = tuple(pose[:2])
        while self.history and gps_stamp-self.history[0][0] > 4.:
            self.history.popleft()
        self.history.append((gps_stamp, xy))
        if len(self.history) < 3:
            return self.status
        origin = self.history[0][1]
        entry, other = sorted(self.ends, key=lambda point: math.dist(xy, point))
        distance = math.dist(xy, entry)
        closing = math.dist(origin, entry)-distance
        if (distance > self.acquisition_range or math.dist(xy, other)-distance < 2*self.arrival_radius
                or (closing <= 0 and distance > self.arrival_radius)):
            return self.status
        if self.ordered is None or self.ordered[0] != entry:
            # The middle edge has identical length for either ordering.
            middle = min((self.inner, self.inner[::-1]),
                         key=lambda m: math.dist(entry, m[0])+math.dist(m[1], other))
            self.ordered = [entry, *middle, other]
            event = dict(t=t, endpoint_range_m=distance, approach_closing_m=closing,
                         ordered_enu=self.ordered, hypothesis="directed_gps_approach")
            self.events.append(event)
            self.status = dict(state="provisional_gps_entrance", assigned=True, stop=False, **event)
        return self.status
