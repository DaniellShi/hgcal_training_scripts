

import os
import numpy as np
import torch
from torch_geometric.data import DataLoader, Data
from torch_cmspepr.dataset import TauDataset
from cmspepr_hgcal_core.datasets import TauPUDataset 
path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '/home/export/dshi2/pytorch_cmspepr_old/cmspepr_hgcal_core/scripts/tau/npz_30PU_1000')

#def tau_dataset(root='data/taus'):
def tau_dataset(root=path):
    dataset = TauDataset(root)
   # dataset.blacklist([ Remove a bunch of bad events
   #     'data/taus/110_nanoML_98.npz',
   #     'data/taus/113_nanoML_13.npz',
   #     'data/taus/124_nanoML_77.npz',
   #     'data/taus/128_nanoML_70.npz',
   #     'data/taus/149_nanoML_90.npz',
   #     'data/taus/153_nanoML_22.npz',
   #     'data/taus/26_nanoML_93.npz',
   #     'data/taus/32_nanoML_45.npz',
   #     'data/taus/5_nanoML_51.npz',
   #     'data/taus/86_nanoML_97.npz',
   #     ])
    return dataset

def tau_dataset_2025(root=path):
    dataset = TauPUDataset(root)
    print(f"Dataset loaded: {len(dataset)} samples from EOS filesystem")
    return dataset

def single_photon_dataset():
    import uptools
    # rootfile = 'data/sapta.root'
    # rootfile = 'data/sapta_Mar24_testNanoML_CloseBy_Photon_100GeV.root'
    #rootfile = 'step3_Gamma_E2_n1000_part1.root'
    #rootfile = 'step3_Gamma_E50_n1000_part1.root'
    #rootfile = 'step3_Kaon_E2_n1000_part7.root'
    #rootfile = 'step3_Pion_E2_n1000_part4.root'
    #rootfile = 'step3_Pion_E3_n1000_part6.root'
    #rootfile = 'step3_Pion_E5_n1000_part10.root'
    #rootfile = 'step3_Pion_E10_n1000_part5.root'
    #rootfile = 'step3_Pion_E25_n1000_part3.root'
    #rootfile = 'step3_Pion_E50_n1000_part1.root'
    #rootfile = 'step3_Pion_E75_n1000_part7.root'
    #rootfile = 'step3_Pion_E100_n1000_part9.root'
    #rootfile = 'step3_Pion_E200_n1000_part2.root'
    #rootfile = 'step3_Pion_E300_n1000_part10.root'
    #rootfile = 'step3_Kaon_E2_n1000_part2.root'
    #rootfile = 'step3_Kaon_E3_n1000_part3.root'
    #rootfile = 'step3_Kaon_E5_n1000_part5.root'
    #rootfile = 'step3_Kaon_E10_n1000_part10.root'
    #rootfile = 'step3_Kaon_E25_n1000_part5.root'
    #rootfile = 'step3_Kaon_E50_n1000_part10.root'
    #rootfile = 'step3_Kaon_E75_n1000_part7.root'
    #rootfile = 'step3_Kaon_E100_n1000_part10.root'
    #rootfile = 'step3_Kaon_E200_n1000_part3.root'
    #rootfile = 'step3_Kaon_E300_n1000_part3.root'
    #rootfile = 'step3_Gamma_E2_n1000_part4.root'
    #rootfile = 'step3_Gamma_E3_n1000_part8.root'
    #rootfile = 'step3_Gamma_E5_n1000_part10.root'
    #rootfile = 'step3_Gamma_E10_n1000_part2.root'
    rootfile = 'step3_Gamma_E300_n1000_part1.root'
    #rootfile = 'step3_Gamma_E50_n1000_part7.root'
    #rootfile = 'step3_Gamma_E75_n1000_part1.root'
    #rootfile = 'step3_Gamma_E100_n1000_part5.root'
    #rootfile = 'step3_Gamma_E200_n1000_part3.root'
    #rootfile = 'step3_Gamma_E300_n1000_part6.root'
    #rootfile = 'step3_Tau_E2_n1000_part2.root'
    #rootfile = 'step3_Tau_E3_n1000_part3.root'
    #rootfile = 'step3_Tau_E5_n1000_part9.root'
    #rootfile = 'step3_Tau_E10_n1000_part10.root'
    #rootfile = 'step3_Tau_E25_n1000_part5.root'
    #rootfile = 'step3_Tau_E50_n1000_part5.root'
    #rootfile = 'step3_Tau_E75_n1000_part7.root'
    #rootfile = 'step3_Tau_E100_n1000_part1.root'
    #rootfile = 'step3_Tau_E200_n1000_part2.root'
    #rootfile = 'step3_Tau_E300_n1000_part3.root'
    branches = [
        b'rechit_eta',
        b'RecHitHGC_energy'
        b'rechit_x',
        b'rechit_y',
        b'rechit_z',
        b'rechit_time',
        b'rechit_flags',
        b'rechit_cluster2d',
        b'rechit_radius',
        # b'rechit_phi', b'rechit_pt',
        # b'rechit_thickness', b'rechit_layer', b'rechit_wafer_u', b'rechit_wafer_v',
        # b'rechit_cell_u', b'rechit_cell_v', b'rechit_detid', b'rechit_isHalf',
        ]

    # See also:
    # https://github.com/cms-pepr/HGCalML/blob/master/modules/datastructures/TrainData_NanoML.py#L233-L235

    def data_iterator():
        for event in uptools.iter_events(rootfile):
            #print(event.keys())
            #print(event['RecHitHGC_energy'])
            #Note: had to change event[b'branch_name'] to event['branch_name'] to avoid key error
            hit_e = event['RecHitHGC_energy']
            hit_t = event['RecHitHGC_time']
            hit_x = event['RecHitHGC_x']
            hit_y = event['RecHitHGC_y']
            hit_z = event['RecHitHGC_z']

            hit_r = np.sqrt(hit_x**2 + hit_y**2 + hit_z**2)
            hit_theta = np.arccos(hit_z/hit_r)
            hit_eta = -np.log(np.tan(hit_theta/2.))

            #print(event['RecHitHGC_BestSimClusterIdx'] != -1) 

            X_stack = np.stack((
                hit_e,
                hit_eta,
                np.zeros_like(hit_e),
                hit_theta,
                hit_r,
                hit_x,
                hit_y,
                hit_z,
                hit_t
                ))#.T
            X = np.array(np.transpose(X_stack))

            #y = (event['RecHitHGC_BestSimClusterIdx'] != -1).astype(np.int32)
            y_results = (event['RecHitHGC_BestSimClusterIdx'] != -1)
            y = np.array(y_results, dtype=np.int32)

            #print(X)
            #print(y)

            # Now split by endcap
            is_pos = hit_z >= 0
            # print(is_pos)
            # print(sum(is_pos))
            # First pos endcap
            yield Data(
                x = torch.from_numpy(X[is_pos]).type(torch.float),
                y = torch.from_numpy(y[is_pos]).type(torch.int),
                #batch = torch.zeros((is_pos).sum()).long()
                batch = torch.zeros(sum(is_pos)).long()
                )
            # Then neg endcap; be sure to flip z quantities
            #X_neg = X[~is_pos]
            #X_neg[:,1] *= -1
            #X_neg[:,8] *= -1
            #yield Data(
            #    x = torch.from_numpy(X_neg).type(torch.float),
            #    y = torch.from_numpy(y[~is_pos]).type(torch.int),
            #    #batch = torch.zeros((~is_pos).sum()).long()
            #    batch = torch.zeros(sum(~is_pos)).long()
            #    )

    return data_iterator()

if __name__ == '__main__':
    for data in single_photon_dataset():
        #print(data.x,data.y,data.batch)
        print(data)
        break
