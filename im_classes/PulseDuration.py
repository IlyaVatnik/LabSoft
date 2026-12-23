'''Pulse duration for the laser power of the day.

The modification depends on the peak temperature of the fiber, which grows as P*sqrt(t)
(heat spreads along the fiber during the shot), so the same dose needs P^2*t = const,
not constant energy P*t. Exponent by SNAP_ThermalModel (repo SNAP): 2.0 for 100 ms
shots, 1.9 for 50 ms, 2.3 for 200 ms.'''

EXPONENT = 2
CHECKED_DEVIATION = 0.05  # the law was checked with the model within +-5 % of the power
MAX_DEVIATION = 0.2  # more than this is a typing or a measurement error


def correctedOpenTime(open_ms, power_calibration, power_today):
    '''Open time (ms) giving the calibration dose. The powers are in the same units;
    0 in either of them - no correction.'''
    if not power_calibration or not power_today:
        return open_ms
    if abs(power_today / power_calibration - 1) > MAX_DEVIATION:
        raise ValueError('measured power %.3f W differs from the calibration power %.3f W by more than %d %%'
                         % (power_today, power_calibration, round(MAX_DEVIATION * 100)))
    return max(1, int(round(open_ms * (power_calibration / power_today) ** EXPONENT)))


def isUnchecked(power_calibration, power_today):
    '''The power is so far from the calibration one that the law was not checked there.'''
    return bool(power_calibration and power_today
                and abs(power_today / power_calibration - 1) > CHECKED_DEVIATION)
