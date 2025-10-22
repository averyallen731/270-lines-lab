import torch

class ParameterSpace:
    
    def __init__(self, gradient, start_pos, 
                 precision=0.0000001, 
                 max_steps=100000):
        self.curr_pos = start_pos
        self.gradient = gradient
        self.precision = precision
        self.steps = [start_pos]        
        self.max_steps = max_steps
   
    def current_position(self):
        return self.curr_pos
        
    def step_to(self, position):
        position = position.float()
        self.steps.append(position)
        self.curr_pos = position
        return self.status()

    ACTIVELY_SEARCHING = 0
    EXCEEDED_STEP_LIMIT = 1
    CONVERGED = 2

    def status(self):
        if len(self.steps) > self.max_steps + 1:
            return ParameterSpace.EXCEEDED_STEP_LIMIT
        elif (len(self.steps) >= 2 and 
              torch.max(torch.abs(self.steps[-1] - self.steps[-2])) < self.precision):
            return ParameterSpace.CONVERGED
        else:
            return ParameterSpace.ACTIVELY_SEARCHING
    

def grad_descent(step_fn, space):
    steps = [space.current_position()]
    while space.status() == ParameterSpace.ACTIVELY_SEARCHING:
        step = step_fn(space.current_position())
        next_pos = space.current_position() + step
        space.step_to(next_pos)
        steps.append(next_pos)
    return steps[-1]


def vanilla_grad_descent(param_space, rate):
    def vanilla_step_fn(pos):
        return -rate * param_space.gradient(pos)
    return grad_descent(vanilla_step_fn, param_space)


class AdagradStepFunction:
    """
    Computes the next step for adagrad.

    The __call__ method takes a position (x,y) as its argument (expressed
    as a 2-dimensional torch.tensor), and returns the next relative step
    that adagrad would take (also expressed as a
    2-dimensional torch.tensor).
        
    """
    def __init__(self, loss_gradient, init_learning_rate, delta = 0.0000001):
        self.sum_squared_gradients = 0.0
        self.delta = delta
        self.loss_gradient = loss_gradient
        self.init_learning_rate = init_learning_rate
        
    def __call__(self, pos):
        squared_gradient = self.loss_gradient(pos) * self.loss_gradient(pos)
        self.sum_squared_gradients += squared_gradient
        learning_rate = (self.init_learning_rate / 
                         (self.delta + 
                          torch.sqrt(self.sum_squared_gradients)))
        return -learning_rate * self.loss_gradient(pos)

def adagrad(param_space, initial_learning_rate=0.5):
    return grad_descent(AdagradStepFunction(param_space.gradient, initial_learning_rate), param_space)

