class Controller:
    def __init__(self, agent, logger=None):
        self.config = agent.config
        self.agent = agent
        self.env = agent.env
        self.logger = logger

    def reset(self):
        return None

    def sample(self, states, epoch=-1, step=-1):
        raise NotImplementedError
