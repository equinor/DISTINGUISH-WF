from __future__ import division
from __future__ import print_function

import argparse
import os
import random

import numpy as np
import csv
from PIL import Image

#import matplotlib
#matplotlib.use("Agg")
#import matplotlib.pyplot as plt

import torch
import torch.optim as optim
import torch.utils.data

import NeuralSim.dcgan as dcgan
import NeuralSim.utils as myutils


# DATASET
class NPYDataset(torch.utils.data.Dataset):

    def __init__(self, filename, n_facies=3):
        self.data = np.load(filename)
        self.n_facies = n_facies
        print("\nDataset loaded")
        print("Shape:", self.data.shape)
        print("Unique values:", np.unique(self.data))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        facies = self.data[idx]
        # (64,64) -> (64,64,3)
        onehot = np.eye(self.n_facies, dtype=np.float32)[facies]
        # (64,64,3) -> (3,64,64)
        onehot = np.transpose(onehot, (2, 0, 1))
        return torch.from_numpy(onehot)

# MAIN
if __name__ == "__main__":

    FileNotFoundError = IOError
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset', default='npy_slices')
    parser.add_argument('--dataroot', default='training_dataset/training_windows_T1.npy')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batchSize', type=int, default=256) # 256 suggested by copilot
    parser.add_argument('--imageSize', type=int, default=64)
    parser.add_argument('--nc', type=int, default=3)
    parser.add_argument('--nz', type=int, default=60)
    parser.add_argument('--ngf', type=int, default=64)
    parser.add_argument('--ndf', type=int,default=64)
    parser.add_argument('--niter', type=int, default=100) # 200 suggested by copilot
    parser.add_argument('--lrD', type=float,default=5e-5)
    parser.add_argument('--lrG', type=float, default=5e-5)
    parser.add_argument('--beta1', type=float, default=0.5)
    parser.add_argument('--cuda', action='store_true')
    parser.add_argument('--ngpu', type=int, default=1)
    parser.add_argument('--clamp_lower', type=float, default=-0.01)
    parser.add_argument('--clamp_upper', type=float, default=0.01)
    parser.add_argument('--Diters', type=int, default=5)
    parser.add_argument('--noBN', action='store_true', default=False)
    parser.add_argument('--n_extra_layers', type=int, default=0)
    parser.add_argument('--experiment', default='geo_facies_gan')
    parser.add_argument('--adam', action='store_true', default=False)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume',default='',help='checkpoint to resume from')

    opt = parser.parse_args()

    print(opt)

    os.makedirs(opt.experiment,exist_ok=True)

    # ==========================================================
    # RANDOM SEED
    # ==========================================================
    opt.manualSeed = 1234

    print("Random Seed:", opt.manualSeed)

    random.seed(opt.manualSeed)
    torch.manual_seed(opt.manualSeed)

    try:

        print("===========================")
        print("GPUs:", torch.cuda.device_count())

        for i in range(torch.cuda.device_count()):
            print("device", i, torch.cuda.get_device_name(i))

    except Exception:
        pass

    device = torch.device(
        opt.device if torch.cuda.is_available()
        else "cpu"
    )

    # ==========================================================
    # DATASET
    # ==========================================================

    dataset = NPYDataset(filename=opt.dataroot, n_facies=opt.nc)

    sample = dataset[0]
    print("\nSanity checks")
    print("Sample shape:", sample.shape)
    print("Sample dtype:", sample.dtype)
    print("Min:", sample.min())
    print("Max:", sample.max())

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=opt.batchSize,
        shuffle=True,
        num_workers=opt.workers,
        pin_memory=False # True only if GPU available
    )

    batch = next(iter(dataloader))
    print("\nBatch shape:", batch.shape)

    # ==========================================================
    # GENERATOR
    # ==========================================================

    if opt.noBN:

        netG = dcgan.DCGAN_G_nobn(
            opt.imageSize,
            opt.nz,
            opt.nc,
            opt.ngf,
            opt.ngpu,
            opt.n_extra_layers
        ).to(device)

    else:

        netG = dcgan.DCGAN_G(
            opt.imageSize,
            opt.nz,
            opt.nc,
            opt.ngf,
            opt.ngpu,
            opt.n_extra_layers
        ).to(device)

    netG.apply(
        myutils.weights_init
    )

    # ==========================================================
    # DISCRIMINATOR
    # ==========================================================

    if opt.noBN:

        netD = dcgan.DCGAN_D_nobn(
            opt.imageSize,
            opt.nz,
            opt.nc,
            opt.ndf,
            opt.ngpu,
            opt.n_extra_layers
        ).to(device)

    else:

        netD = dcgan.DCGAN_D(
            opt.imageSize,
            opt.nz,
            opt.nc,
            opt.ndf,
            opt.ngpu,
            opt.n_extra_layers
        ).to(device)

    netD.apply(
        myutils.weights_init
    )


    # ==========================================================
    # LATENT VECTORS
    # ==========================================================

    noise_vec = torch.FloatTensor(
        opt.batchSize,
        opt.nz,
        1,
        1
    ).to(device)

    fixed_checkpoint_noise = torch.randn(
        10,
        opt.nz,
        1,
        1,
        device=device
    )

    # ==========================================================
    # OPTIMIZERS
    # ==========================================================

    if opt.adam:

        optimizerD = optim.Adam(
            netD.parameters(),
            lr=opt.lrD,
            betas=(opt.beta1, 0.999)
        )

        optimizerG = optim.Adam(
            netG.parameters(),
            lr=opt.lrG,
            betas=(opt.beta1, 0.999)
        )

    else:

        optimizerD = optim.RMSprop(
            netD.parameters(),
            lr=opt.lrD
        )

        optimizerG = optim.RMSprop(
            netG.parameters(),
            lr=opt.lrG
        )


    # ==========================================================
    # TRAINING LOOP
    # ==========================================================

    disc_iterations = 0
    gen_iterations = 0
    start_epoch = 0

    lossD_history = []
    lossG_history = []

    epoch_history = []
    disc_history = []
    gen_history = []

    if opt.resume:
        print(f"Resuming from {opt.resume}")

        checkpoint = torch.load(
            opt.resume,
            map_location=device
        )

        fixed_checkpoint_noise = checkpoint[
            'fixed_checkpoint_noise'
        ].to(device)

        netG.load_state_dict(
            checkpoint[
                'netG_state_dict'
            ]
        )

        netD.load_state_dict(
            checkpoint[
                'netD_state_dict'
            ]
        )

        optimizerG.load_state_dict(
            checkpoint[
                'optimizerG_state_dict'
            ]
        )

        optimizerD.load_state_dict(
            checkpoint[
                'optimizerD_state_dict'
            ]
        )

        start_epoch = (
            checkpoint['epoch']
            + 1
        )

        gen_iterations = (
            checkpoint[
                'gen_iterations'
            ]
        )

        lossD_history = (
            checkpoint.get(
                'lossD_history',
                []
            )
        )

        lossG_history = (
            checkpoint.get(
                'lossG_history',
                []
            )
        )

        disc_iterations = (
            checkpoint.get(
                'disc_iterations',
                0
            )
        )

        epoch_history = (
            checkpoint.get(
                'epoch_history',
                []
            )
        )

        disc_history = (
            checkpoint.get(
                'disc_history',
                []
            )
        )

        gen_history = (
            checkpoint.get(
                'gen_history',
                []
            )
        )

        print(
            f"Resuming at epoch "
            f"{start_epoch}"
        )

        print(
            f"Generator updates: "
            f"{gen_iterations}"
        )

    loss_csv = os.path.join(
        opt.experiment,
        "loss_history.csv"
    )

    if opt.resume:

        with open(
            loss_csv,
            "w",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "epoch",
                "disc_iteration",
                "gen_iteration",
                "lossD",
                "lossG"
            ])

            for row in zip(
                epoch_history,
                disc_history,
                gen_history,
                lossD_history,
                lossG_history
            ):
                writer.writerow(row)

    else:

        with open(
            loss_csv,
            "w",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "epoch",
                "disc_iteration",
                "gen_iteration",
                "lossD",
                "lossG"
            ])


    for epoch in range(start_epoch, opt.niter):

        data_iter = iter(dataloader)

        i = 0

        while i < len(dataloader):

            for p in netD.parameters():
                p.requires_grad = True

            if (
                (start_epoch == 0 and gen_iterations < 25)
                or
                (gen_iterations % 500 == 0)
            ):
                Diters = 25
            else:
                Diters = opt.Diters

            j = 0

            while j < Diters and i < len(dataloader):

                j += 1

                for p in netD.parameters():

                    p.data.clamp_(
                        opt.clamp_lower,
                        opt.clamp_upper
                    )

                try:
                    data = next(data_iter)

                except StopIteration:

                    data_iter = iter(dataloader)
                    data = next(data_iter)

                i += 1

                # FIXED
                x_real = data.to(device)

                netD.zero_grad()

                errD_real = netD(
                    x_real
                ).mean()

                x_fake = netG(
                    noise_vec.normal_(0, 1)
                ).detach()

                errD_fake = netD(
                    x_fake
                ).mean()

                errD = -(
                    errD_real -
                    errD_fake
                )

                errD.backward()

                optimizerD.step()
                disc_iterations += 1

            for p in netD.parameters():
                p.requires_grad = False

            netG.zero_grad()

            x_fake = netG(
                noise_vec.normal_(0, 1)
            )

            errG = -netD(
                x_fake
            ).mean()

            errG.backward()

            optimizerG.step()

            gen_iterations += 1

            # Store losses at every generator update
            lossD_history.append(errD.item())
            lossG_history.append(errG.item())

            epoch_history.append(
                epoch
            )

            disc_history.append(
                disc_iterations
            )

            gen_history.append(
                gen_iterations
            )

            with open(loss_csv, "a", newline="") as f:

                writer = csv.writer(f)

                writer.writerow([
                    epoch,
                    disc_iterations,
                    gen_iterations,
                    errD.item(),
                    errG.item()
                ])

            print(
                f'[{epoch}/{opt.niter-1}]'
                f'[{i}/{len(dataloader)}]'
                f'[{gen_iterations}] '
                f'Loss_D: {errD.item():.5f} '
                f'Loss_G: {errG.item():.5f}'
            )

        if epoch % 5 == 0:

            # --------------------------------------------------
            # Create epoch folder FIRST
            # --------------------------------------------------

            epoch_dir = os.path.join(
                opt.experiment,
                f"epoch_{epoch:03d}"
            )

            os.makedirs(
                epoch_dir,
                exist_ok=True
            )

            # --------------------------------------------------
            # Save networks
            # --------------------------------------------------

            torch.save(
                netG.state_dict(),
                os.path.join(
                    epoch_dir,
                    f"netG_epoch_{epoch}.pth"
                )
            )

            torch.save(
                netD.state_dict(),
                os.path.join(
                    epoch_dir,
                    f"netD_epoch_{epoch}.pth"
                )
            )

            # --------------------------------------------------
            # Save full resumable checkpoint
            # --------------------------------------------------

            checkpoint = {

                'epoch': epoch,

                'disc_iterations':
                    disc_iterations,

                'epoch_history':
                    epoch_history,

                'disc_history':
                    disc_history,

                'gen_history':
                    gen_history,

                'gen_iterations': gen_iterations,

                'netG_state_dict':
                    netG.state_dict(),

                'netD_state_dict':
                    netD.state_dict(),

                'optimizerG_state_dict':
                    optimizerG.state_dict(),

                'optimizerD_state_dict':
                    optimizerD.state_dict(),

                'lossD_history':
                    lossD_history,

                'lossG_history':
                    lossG_history,

                'fixed_checkpoint_noise':
                    fixed_checkpoint_noise.cpu()
            }

            torch.save(
                checkpoint,
                os.path.join(
                    epoch_dir,
                    "checkpoint.pth"
                )
            )

            # --------------------------------------------------
            # Generate 10 realizations
            # --------------------------------------------------

            with torch.no_grad():

                fake = netG(
                    fixed_checkpoint_noise
                )

                print(
                    f"Checkpoint fake shape: "
                    f"{fake.shape}"
                )

                facies = torch.argmax(
                    fake,
                    dim=1
                )

                vals, counts = np.unique(
                    facies.cpu().numpy(),
                    return_counts=True
                )

                with open(
                    os.path.join(
                        epoch_dir,
                        "facies_stats.txt"
                    ),
                    "w"
                ) as f:

                    total = counts.sum()

                    for v, c in zip(
                        vals,
                        counts
                    ):

                        f.write(
                            f"Facies {v}: "
                            f"{100*c/total:.2f}%\n"
                        )

            # --------------------------------------------------
            # Save generated facies
            # --------------------------------------------------

            np.save(
                os.path.join(
                    epoch_dir,
                    "generated_facies.npy"
                ),
                facies.cpu().numpy()
            )

            # --------------------------------------------------
            # Color map
            # --------------------------------------------------

            colors = np.array([
                [0.4, 0.4, 0.4],
                [1.0, 0.9, 0.1],
                [0.0, 0.6, 1.0]
            ])

            # --------------------------------------------------
            # Save 10 PNG realizations
            # --------------------------------------------------

            for k in range(10):

                img = facies[k].cpu().numpy()

                rgb = colors[img]

                rgb_uint8 = (
                    255 * rgb
                ).astype(np.uint8)

                Image.fromarray(
                    rgb_uint8
                ).save(
                    os.path.join(
                        epoch_dir,
                        f"sample_{k:02d}.png"
                    )
                )

            # --------------------------------------------------
            # Save losses
            # --------------------------------------------------

            np.save(
                os.path.join(
                    epoch_dir,
                    "lossD.npy"
                ),
                np.array(
                    lossD_history
                )
            )

            np.save(
                os.path.join(
                    epoch_dir,
                    "lossG.npy"
                ),
                np.array(
                    lossG_history
                )
            )

            # --------------------------------------------------
            # Loss summary
            # --------------------------------------------------

            with open(
                os.path.join(
                    epoch_dir,
                    "loss_summary.txt"
                ),
                "w"
            ) as f:

                f.write(
                    f"Last Loss_D: "
                    f"{lossD_history[-1]:.6f}\n"
                )

                f.write(
                    f"Last Loss_G: "
                    f"{lossG_history[-1]:.6f}\n"
                )

                f.write(
                    f"Generator Iterations: "
                    f"{gen_iterations}\n"
                )

            print(
                f"Checkpoint saved at epoch {epoch}"
            )