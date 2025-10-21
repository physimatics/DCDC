import os
import numpy as np
import numpy.random as npr
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torchdiffeq import odeint_adjoint as odeint

for _ in range(10):
    random_seed = np.random.randint(0, 10000)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    def create_directory(directory):
        try:
            if not os.path.exists(directory):
                os.makedirs(directory)
        except OSError:
            print("Error: Failed to create the directory.")

    # random_seed를 이름으로 갖는 폴더 생성
    create_directory(f"seed_{random_seed}")

    class LatentODEfunc(nn.Module):

        def __init__(self, latent_dim=4, nhidden=20):
            super(LatentODEfunc, self).__init__()
            self.elu = nn.ELU(inplace=True)
            self.fc1 = nn.Linear(latent_dim, nhidden)
            self.fc2 = nn.Linear(nhidden, nhidden)
            self.fc3 = nn.Linear(nhidden, latent_dim)
            self.nfe = 0

        def forward(self, t, x):
            self.nfe += 1
            out = self.fc1(x)
            out = self.elu(out)
            out = self.fc2(out)
            out = self.elu(out)
            out = self.fc3(out)
            return out

    class RecognitionRNN(nn.Module):

        def __init__(self, latent_dim=4, obs_dim=2, nhidden=25, nbatch=1):
            super(RecognitionRNN, self).__init__()
            self.nhidden = nhidden
            self.nbatch = nbatch
            self.i2h = nn.Linear(obs_dim + nhidden, nhidden)
            self.h2o = nn.Linear(nhidden, latent_dim * 2)

        def forward(self, x, h):
            combined = torch.cat((x, h), dim=1)
            h = torch.tanh(self.i2h(combined))
            out = self.h2o(h)
            return out, h

        def initHidden(self):
            return torch.zeros(self.nbatch, self.nhidden)

    class Decoder(nn.Module):

        def __init__(self, latent_dim=4, obs_dim=2, nhidden=20):
            super(Decoder, self).__init__()
            self.relu = nn.ReLU(inplace=True)
            self.fc1 = nn.Linear(latent_dim, nhidden)
            self.fc2 = nn.Linear(nhidden, obs_dim)

        def forward(self, z):
            out = self.fc1(z)
            out = self.relu(out)
            out = self.fc2(out)
            return out

    class RunningAverageMeter(object):
        """Computes and stores the average and current value"""

        def __init__(self, momentum=0.99):
            self.momentum = momentum
            self.reset()

        def reset(self):
            self.val = None
            self.avg = 0

        def update(self, val):
            if self.val is None:
                self.avg = val
            else:
                self.avg = self.avg * self.momentum + val * (1 - self.momentum)
            self.val = val

    def log_normal_pdf(x, mean, logvar):
        const = torch.from_numpy(np.array([2. * np.pi])).float().to(x.device)
        const = torch.log(const)
        return -.5 * (const + logvar + (x - mean) ** 2. / torch.exp(logvar))


    def normal_kl(mu1, lv1, mu2, lv2):
        v1 = torch.exp(lv1)
        v2 = torch.exp(lv2)
        lstd1 = lv1 / 2.
        lstd2 = lv2 / 2.

        kl = lstd2 - lstd1 + ((v1 + (mu1 - mu2) ** 2.) / (2. * v2)) - .5
        return kl

    latent_dim = 4
    nhidden = 25
    rnn_nhidden = 25
    obs_dim = 2
    noise_std = .1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #csvdata
    data = np.loadtxt('buck.csv', delimiter=',')
    mean = data[:, 1:3].mean(axis=0)
    std = data[:, 1:3].std(axis=0) + 1e-6  # 0 나눗셈 방지
    data[:, 1:3] = (data[:, 1:3] - mean) / std

    samp_trajs = torch.from_numpy(data[:100,1:3]).float().reshape(1, -1, 2).to(device)
    samp_ts = torch.from_numpy(data[:100,0]).float().to(device)
    test_trajs = torch.from_numpy(data[100:150,1:3]).float().reshape(1, -1, 2).to(device)
    test_ts = torch.from_numpy(data[:150,0]).float().to(device)

    func = LatentODEfunc(latent_dim, nhidden).to(device)
    rec = RecognitionRNN(latent_dim, obs_dim, rnn_nhidden, 1).to(device)
    dec = Decoder(latent_dim, obs_dim, nhidden).to(device)
    params = (list(func.parameters()) + list(dec.parameters()) + list(rec.parameters()))
    optimizer = optim.Adam(params, lr=0.02)
    loss_meter = RunningAverageMeter()

    for itr in range(1, 3000 + 1):
            optimizer.zero_grad()
            # backward in time to infer q(z_0)
            h = rec.initHidden().to(device)
            for t in reversed(range(samp_trajs.size(1))):
                obs = samp_trajs[:, t, :]
                out, h = rec.forward(obs, h)
            qz0_mean, qz0_logvar = out[:, :latent_dim], out[:, latent_dim:]
            epsilon = torch.randn(qz0_mean.size()).to(device)
            z0 = epsilon * torch.exp(.5 * qz0_logvar) + qz0_mean

            # forward in time and solve ode for reconstructions
            pred_z = odeint(func, z0, samp_ts).permute(1, 0, 2)
            pred_x = dec(pred_z)

            # compute loss
            noise_std_ = torch.zeros(pred_x.size()).to(device) + noise_std
            noise_logvar = 2. * torch.log(noise_std_).to(device)
            logpx = log_normal_pdf(
                samp_trajs, pred_x, noise_logvar).sum(-1).sum(-1)

            pz0_mean = pz0_logvar = torch.zeros(z0.size()).to(device)
            analytic_kl = normal_kl(qz0_mean, qz0_logvar,
                                    pz0_mean, pz0_logvar).sum(-1)
            # kl_weight = min(1.0, itr / 1000.0)
            loss = torch.mean(-logpx + analytic_kl, dim=0)
            loss.backward()
            optimizer.step()
            loss_meter.update(loss.item())

            print('Iter: {}, running avg elbo: {:.4f}'.format(itr, -loss_meter.avg))
            if itr % 10 == 0:
                with torch.no_grad():
                    pred_x_np = pred_x[0].cpu().numpy()
                    real_x_np = samp_trajs[0].cpu().numpy()
                    test_x_np = test_trajs[0].cpu().numpy()

                    # future prediction
                    future_z = odeint(func, z0, test_ts).permute(1, 0, 2)
                    future_x = dec(future_z)
                    future_x_np = future_x[0].cpu().numpy()[-50:]

                    # latent trajectory
                    latent_np = pred_z[:, 0, :].cpu().numpy()

                    # ---- subplot (1, 2) ----
                    fig, (ax_obs, ax_latent) = plt.subplots(1, 2, figsize=(12, 5))

                    # --- Observation Space ---
                    ax_obs.plot(real_x_np[:, 0], real_x_np[:, 1], 'g', label='train (real)')
                    ax_obs.plot(pred_x_np[:, 0], pred_x_np[:, 1], 'r', label='train (pred)')
                    ax_obs.plot(test_x_np[:, 0], test_x_np[:, 1], 'k--', label='test (real)')
                    ax_obs.plot(future_x_np[:, 0], future_x_np[:, 1], 'c--', label='test (pred)')
                    ax_obs.scatter(real_x_np[0, 0], real_x_np[0, 1], c='black', marker='x', label='start')
                    ax_obs.set_title("Trajectory in Observation Space")
                    ax_obs.set_xlabel("x0")
                    ax_obs.set_ylabel("x1")
                    ax_obs.axis("equal")
                    ax_obs.grid(True)
                    ax_obs.legend()

                    # --- Latent Space ---
                    if latent_np.shape[1] >= 2:
                        ax_latent.plot(latent_np[:, 0], latent_np[:, 1], 'b', label='z0 vs z1')
                        ax_latent.scatter(latent_np[0, 0], latent_np[0, 1], c='black', marker='x', label='start')
                    if latent_np.shape[1] >= 3:
                        ax_latent.plot(latent_np[:, 0], latent_np[:, 2], 'g--', label='z0 vs z2')
                    ax_latent.set_title("Trajectory in Latent Space")
                    ax_latent.set_xlabel("z[0]")
                    ax_latent.set_ylabel("z[1] or z[2]")
                    ax_latent.axis("equal")
                    ax_latent.grid(True)
                    ax_latent.legend()

                    fig.suptitle(f"Latent ODE Dynamics @ Iter {itr}", fontsize=14)
                    fig.tight_layout()
                    fig.subplots_adjust(top=0.88)  # title 공간 확보
                    plt.savefig(f'seed_{random_seed}/iter_{itr:04d}.png', dpi=300)
                    plt.close()