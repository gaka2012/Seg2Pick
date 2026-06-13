"""
Some basic code to generate synthetic resonances for pre-training. Brownian motion idea is to emulate
the smoothly varying nature of the resonances.
"""
import numpy as np

class BrownianMotion:
    delta_t = 0.1
    lower_bound = 0.0
    upper_bound = 1.0

    def reflect_boundary(self, value, lower_bound, upper_bound):
        if value < lower_bound:
            return 2 * lower_bound - value
        elif value > upper_bound:
            return 2 * upper_bound - value
        return value

    def __call__(self, scale, num_points):

        delta_x = np.random.normal(0, scale=np.sqrt(self.delta_t), size=num_points)
        brownian_motion = np.cumsum(delta_x) + scale

        # Apply reflecting boundary condition
        bounded_brownian_motion = [self.reflect_boundary(x, self.lower_bound, self.upper_bound) for x in brownian_motion]
        if np.random.random() > 0.5:
            bounded_brownian_motion = np.flip(bounded_brownian_motion)
        return np.array(bounded_brownian_motion)

class SyntheticResonances:
    CHANCE_FULL_WIDTH = 0.3
    def __init__(self, num_resonances_mean, amplitude, image_shape):
        self.num_resonances_mean = num_resonances_mean
        self.amplitude = amplitude
        self.brownian_motion = BrownianMotion()

        self.image_shape = image_shape
        self.height = image_shape[0]
        first_weights_len = self.height//10 + self.height // 3
        self.weights  = np.concatenate([ np.ones(self.height - first_weights_len), np.ones(self.height // 3) * 4,np.zeros(self.height//10)])
        self.weights /= np.sum(self.weights) 
    
    def generate(self, image):
        resonances = np.zeros_like(image)
        masks = np.zeros_like(image)
        num_resonances = max(7, np.random.poisson(self.num_resonances_mean))
        
        resonance_indices = np.random.choice(self.height, num_resonances, p=self.weights, replace=False)
        
        amplitude_multiplier = 1* np.random.uniform(1, 1.75) * num_resonances/2
        for index in resonance_indices:
            if np.random.random() > 0.2:
                resonances[index], masks[index] = self._create_single_resonance(amplitude_multiplier)
            else:
                resonance_height = np.maximum(np.random.poisson(2), 2)
                results = [self._create_single_resonance(3*amplitude_multiplier) for _ in range(resonance_height)]
                resonances[index:index+resonance_height] = np.vstack([outputs[0] for outputs in results])
                masks[index:index+resonance_height] = np.vstack([outputs[1] for outputs in results])

        return image + resonances, masks

    def _create_single_resonance(self, image_resonance_multiplier):

        rand = np.random.random()
        image_width = self.image_shape[1]
        if rand < self.CHANCE_FULL_WIDTH:
            start_idx = 0
            width = self.image_shape[1]
        else:
            min_width = 10
            start_idx = np.random.randint(0, image_width - min_width)
            width = np.random.randint(min_width, image_width - start_idx)

        resonance = np.zeros((image_width))
        mask = np.zeros((image_width), dtype=np.uint8)
        resonance[start_idx:start_idx+width] =  np.abs(image_resonance_multiplier * self.brownian_motion(self.amplitude , width))[:width] + self.amplitude/2
        mask[start_idx:start_idx+width] = 1
        return resonance, mask