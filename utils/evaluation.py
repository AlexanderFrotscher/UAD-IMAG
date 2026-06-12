__author__ = "Alexander Frotscher"
__email__ = "alexander.frotscher@student.uni-tuebingen.de"

import pickle
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_curve

from utils.metrics import betti0_error, fpr
from utils.helpers import (
    find_best_dice,
    calc_metrics,
    median_filter_3D,
    norm_ndarray,
)


def evaluate(
    conf,
    my_volume: torch.Tensor,
    my_labels: torch.Tensor,
    project_path: str,
):
    """This function evaluates anomaly maps with the Dice Score, Betti-0, HD95 and AUPRC. Median filtering is applied as post-processing.

    Parameters
    ----------
    conf : ml_collections.ConfigDict
        The config
    my_volume : torch.Tensor
        A tensor of shape (B, C, H, W, D) containing the anomaly maps
    my_labels : torch.Tensor
        A tensor of shape (B, H, W, D) containing the binary segmentations
    project_path : str
        The path to the root directory. Needed to save the output .csv's
    """

    directory = project_path + os.path.dirname(conf.eval.output)
    my_volume = torch.cat(my_volume, dim=0)
    my_labels = torch.cat(my_labels, dim=0)
    my_volume = my_volume[:, 0]  # remove channel dimension
    my_volume = my_volume.numpy()
    my_labels = my_labels.numpy()
    
    if conf.eval.save:
        np.save(f'{directory}/nd-anomaly_map',my_volume)
        np.save(f'{directory}/nd-label_map',my_labels)

    if conf.eval.calc_thr: ### This is done by aggregating the complete healthy validation set in one vector
        my_volume = my_volume[
            ~my_labels
        ]  # for fpr we only want to evaluate brain voxels --> labels are modified in eval_script
        my_labels = my_labels[~my_labels]
        all_fpr, tpr, thresholds = roc_curve(my_labels.ravel(), my_volume.ravel())
        for max_fpr in conf.eval.fpr:
            th = thresholds[all_fpr < max_fpr][-1].item()
            th = round(th,5)
            print(f"FPR equal to {max_fpr} is achieved with threshold equal to {th}")
        segmentation = np.where(my_volume > conf.eval.opt_thr, 1.0, 0.0)
        opt_fpr = fpr(segmentation, my_labels).item()
        print(
            f"The FPR equal to {opt_fpr} is achieved with the optimal threshold on the validation set equal to {conf.eval.opt_thr}"
        )
    else:
        if conf.eval.data_is_healthy: # remember that labels are now True for background and False for the brain this is done for fpr
            mean_scores = {}
            subject_scores = {}
            mean_scores_mf = {}
            subject_scores_mf = {}
            my_volume_mf = np.copy(my_volume)
            my_volume_mf = median_filter_3D(my_volume_mf, conf.postprocessing.kernel_size)
            if my_volume.shape[-1] == 1:  # check if we do slice evaluation
                my_volume = my_volume[:, :, :, 0]
                my_volume_mf = my_volume_mf[:, :, :, 0]
                my_labels = my_labels[:, :, :, 0]
            for thr, my_fpr in zip(conf.eval.thr_fpr, conf.eval.fpr):
                segmentation = np.where(my_volume > thr, 1.0, 0.0)
                betti = betti0_error(segmentation, np.zeros_like(my_labels))
                mean_betti = np.mean(betti).item()
                segmentation_mf = np.where(my_volume_mf > thr, 1.0, 0.0)
                betti_mf = betti0_error(segmentation_mf, np.zeros_like(my_labels))
                mean_betti_mf = np.mean(betti_mf).item()
                mean_scores[f"FPR-{my_fpr}"] = [mean_betti]
                mean_scores_mf[f"FPR-{my_fpr}"] = [mean_betti_mf]
                subject_scores[f"FPR-{my_fpr}"] = [betti.tolist()]
                subject_scores_mf[f"FPR-{my_fpr}"] = [betti_mf.tolist()]

            #flatten subjects to calculate fpr for only foreground
            fpr_volumes = []
            fpr_labels = []
            fpr_volumes_mf = []
            for volume, volume_mf, label in zip(my_volume, my_volume_mf, my_labels):
                fpr_volumes.append(volume[~label])
                fpr_labels.append(label[~label])
                fpr_volumes_mf.append(volume_mf[~label])

            for thr, my_fpr in zip(conf.eval.thr_fpr, conf.eval.fpr):
                s_fpr = []
                s_fpr_mf = []
                for vol, vol_mf, lbls in zip(fpr_volumes, fpr_volumes_mf, fpr_labels):
                    vol = np.where(vol > thr, 1.0, 0.0)
                    vol_mf = np.where(vol_mf > thr, 1.0, 0.0)
                    s_fpr.append(fpr(vol, lbls).item())
                    s_fpr_mf.append(fpr(vol_mf, lbls).item())
                subject_scores[f"FPR-{my_fpr}"].append(s_fpr)  
                mean_scores[f"FPR-{my_fpr}"].append(np.mean(np.asarray(s_fpr)).item())
                subject_scores_mf[f"FPR-{my_fpr}"].append(s_fpr_mf)  
                mean_scores_mf[f"FPR-{my_fpr}"].append(np.mean(np.asarray(s_fpr_mf)).item())   
            if conf.eval.distribution:
                filehandler = open(f"{directory}/healthy-metric-distribution.obj", "wb")
                pickle.dump([subject_scores, subject_scores_mf], filehandler)
                filehandler.close
            df = pd.DataFrame.from_dict(
                mean_scores, orient="index", columns=["Betti-0", "FPR"]
            )
            df.index.name = "thr"
            df.to_csv(f"{project_path}/{conf.eval.output}")

            df_mf = pd.DataFrame.from_dict(
                mean_scores_mf, orient="index", columns=["Betti-0", "FPR"]
            )
            df_mf.index.name = "thr"
            df_mf.to_csv(f"{project_path}/{conf.eval.output_mf}")

        else:
            aupr = average_precision_score(
                my_labels.ravel(), norm_ndarray(my_volume).ravel()
            )
            mean_scores = {}
            subject_scores = {}
            best_thr = find_best_dice(conf, my_volume, my_labels)
            my_volume_mf = np.copy(my_volume)
            my_volume_mf = median_filter_3D(my_volume_mf, conf.postprocessing.kernel_size)
            if my_volume.shape[-1] == 1:  # check if we do slice evaluation
                my_volume = my_volume[:, :, :, 0]
                my_volume_mf = my_volume_mf[:, :, :, 0]
                my_labels = my_labels[:, :, :, 0]
            m_dice, s_dice, m_betti, s_betti, m_hd, s_hd = calc_metrics(
                my_volume, my_labels, best_thr
            )
            mean_scores[best_thr] = [m_dice, m_betti, m_hd]
            subject_scores[best_thr] = [s_dice, s_betti, s_hd]
            for thr, my_fpr in zip(conf.eval.thr_fpr, conf.eval.fpr):
                m_dice, s_dice, m_betti, s_betti, m_hd, s_hd = calc_metrics(
                    my_volume, my_labels, thr
                )
                mean_scores[f"FPR-{my_fpr}"] = [m_dice, m_betti, m_hd]
                subject_scores[f"FPR-{my_fpr}"] = [s_dice, s_betti, s_hd]
            mean_scores["AUPRC"] = [aupr]

            del my_volume

            aupr_mf = average_precision_score(
                my_labels.ravel(), norm_ndarray(my_volume_mf).ravel()
            )
            mean_scores_mf = {}
            subject_scores_mf = {}
            best_thr_mf = find_best_dice(conf, my_volume_mf, my_labels)
            m_dice, s_dice, m_betti, s_betti, m_hd, s_hd = calc_metrics(
                my_volume_mf, my_labels, best_thr
            )
            mean_scores_mf[best_thr] = [m_dice, m_betti, m_hd]
            subject_scores_mf[best_thr] = [s_dice, s_betti, s_hd]
            m_dice, s_dice, m_betti, s_betti, m_hd, s_hd = calc_metrics(
                my_volume_mf, my_labels, best_thr_mf
            )
            mean_scores_mf[best_thr_mf] = [m_dice, m_betti, m_hd]
            subject_scores_mf[best_thr_mf] = [s_dice, s_betti, s_hd]

            for thr, my_fpr in zip(conf.eval.thr_fpr, conf.eval.fpr):
                m_dice, s_dice, m_betti, s_betti, m_hd, s_hd = calc_metrics(
                    my_volume_mf, my_labels, thr
                )
                mean_scores_mf[f"FPR-{my_fpr}"] = [m_dice, m_betti, m_hd]
                subject_scores_mf[f"FPR-{my_fpr}"] = [s_dice, s_betti, s_hd]
            mean_scores_mf["AUPRC"] = [aupr_mf]

            if conf.eval.distribution:
                filehandler = open(f"{directory}/metric-distribution.obj", "wb")
                pickle.dump([subject_scores,subject_scores_mf],filehandler)
                filehandler.close

            df = pd.DataFrame.from_dict(
                mean_scores, orient="index", columns=["Dice", "Betti-0", "HD95"]
            )
            df.index.name = "thr"
            df.to_csv(f"{project_path}/{conf.eval.output}")

            df_mf = pd.DataFrame.from_dict(
                mean_scores_mf, orient="index", columns=["Dice", "Betti-0", "HD95"]
            )
            df_mf.index.name = "thr"
            df_mf.to_csv(f"{project_path}/{conf.eval.output_mf}")
