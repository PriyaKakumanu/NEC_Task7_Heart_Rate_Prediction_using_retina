import numpy as np
import skfuzzy as fuzz


class FuzzyQualityEvaluator:
    def __init__(self):
        self.signal_std_x = np.arange(0, 70, 1)
        self.peak_strength_x = np.arange(0, 1.01, 0.01)
        self.motion_x = np.arange(0, 50, 1)

        self.low_std = fuzz.trimf(self.signal_std_x, [0, 0, 20])
        self.medium_std = fuzz.trimf(self.signal_std_x, [10, 25, 40])
        self.high_std = fuzz.trimf(self.signal_std_x, [30, 70, 70])

        self.low_strength = fuzz.trimf(self.peak_strength_x, [0, 0, 0.2])
        self.medium_strength = fuzz.trimf(self.peak_strength_x, [0.1, 0.4, 0.7])
        self.high_strength = fuzz.trimf(self.peak_strength_x, [0.5, 1.0, 1.0])

        self.low_motion = fuzz.trimf(self.motion_x, [0, 0, 10])
        self.medium_motion = fuzz.trimf(self.motion_x, [5, 15, 30])
        self.high_motion = fuzz.trimf(self.motion_x, [20, 50, 50])

    def evaluate(self, signal_std, peak_strength, motion):
        std_low = fuzz.interp_membership(self.signal_std_x, self.low_std, signal_std)
        std_med = fuzz.interp_membership(self.signal_std_x, self.medium_std, signal_std)
        std_high = fuzz.interp_membership(self.signal_std_x, self.high_std, signal_std)

        strength_low = fuzz.interp_membership(self.peak_strength_x, self.low_strength, peak_strength)
        strength_med = fuzz.interp_membership(self.peak_strength_x, self.medium_strength, peak_strength)
        strength_high = fuzz.interp_membership(self.peak_strength_x, self.high_strength, peak_strength)

        motion_low = fuzz.interp_membership(self.motion_x, self.low_motion, motion)
        motion_med = fuzz.interp_membership(self.motion_x, self.medium_motion, motion)
        motion_high = fuzz.interp_membership(self.motion_x, self.high_motion, motion)

        rule1 = min(strength_high, motion_low)
        rule2 = min(strength_med, motion_low)
        rule3 = min(strength_high, motion_med)
        rule4 = min(strength_low, motion_high)
        rule5 = min(std_low, strength_high, motion_low)

        quality_values = np.arange(0, 1.01, 0.01)
        quality_activation = np.zeros_like(quality_values)
        quality_activation = np.fmax(quality_activation, rule1 * fuzz.trimf(quality_values, [0.6, 0.8, 1.0]))
        quality_activation = np.fmax(quality_activation, rule2 * fuzz.trimf(quality_values, [0.4, 0.6, 0.8]))
        quality_activation = np.fmax(quality_activation, rule3 * fuzz.trimf(quality_values, [0.3, 0.5, 0.7]))
        quality_activation = np.fmax(quality_activation, rule4 * fuzz.trimf(quality_values, [0, 0.2, 0.4]))
        quality_activation = np.fmax(quality_activation, rule5 * fuzz.trimf(quality_values, [0.7, 0.85, 1.0]))

        if np.sum(quality_activation) == 0:
            return 0.0
        return float(fuzz.defuzz(quality_values, quality_activation, "centroid"))
