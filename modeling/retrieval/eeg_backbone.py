from torch import nn


class EEGProjectRidge(nn.Module):
    def __init__(self, z_dim, c_num, timesteps):
        super(EEGProjectRidge, self).__init__()
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps

        self.input_dim = self.c_num * (self.timesteps[1] - self.timesteps[0])
        proj_dim = z_dim
        self.model = nn.Linear(self.input_dim, proj_dim)

    def forward(self, x):
        x = x.view(x.shape[0], self.input_dim)
        x = self.model(x)
        x = x.unsqueeze(1)  # B, 1, proj_dim
        return x
