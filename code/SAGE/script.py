import numpy as np
import os, sys
import shutil
import time

begin_time = time.time()
os.chdir(sys.path[0])

# 参数区
dataset = ['Cora']
epochs = 500
crite = ['acc']
co = [0.4]
o = [0.5]
hidden = [32]

for data in dataset:
    for cri in crite:
        for m in range(len(o)):
            for hid in hidden:
                k_times = 20
                save_file_name = f'pua_result_{data}_{co[m]}_{o[m]}_{cri}_{hid}'
                if os.path.exists(save_file_name) == True:
                    shutil.rmtree(save_file_name)
                os.makedirs(save_file_name)
                result_dict = {}
                seeds = np.arange(20)
                level_dict = {'node': ['unbiased', '0.4', '0.6', '0.8'], 'struc': ['0.4', '0.6', '0.8']}
                for bias_type in ['node', 'struc']:
                    for level in level_dict[bias_type]: 
                        for k in range(k_times):  
                            os.system(
                                f'python main.py'
                                f' --dataset {data}'
                                f' --co {co[m]}'
                                f' --co {o[m]}'
                                f' --save_file_name {save_file_name}'
                                f' --use_scheduler False'
                                f' --epochs {epochs}'
                                f' --seed {int(seeds[k] * 10)}'
                                f' --bias_type {bias_type}'
                                f' --level {level}'
                                f' --save_result True'
                                f' --crite {cri}'
                                f' --hidden {hid}'
                            )
                        with open(f'./{save_file_name}/{data}_{bias_type}_{level}.result', 'r') as f:
                            key = f'{bias_type}_{level}'
                            result_dict[key] = {}
                            result_dict[key]['o'] = []
                            result_dict[key]['c'] = []
                            result_dict[key]['co'] = []
                            lines = f.readlines()
                            for line in lines:
                                line = line.strip().split('\t')
                                result_dict[key]['o'].append(float(line[1]))
                                result_dict[key]['c'].append(float(line[2]))
                                result_dict[key]['co'].append(float(line[3]))
                with open(f'./{save_file_name}/{data}.meanresult', 'w') as f:
                    for key, value in result_dict.items():
                        f.write('{}'.format(key))
                        print('{}'.format(key), end="")
                        for k, v in value.items():
                            f.write('\t{}: {:5f}\t{:8f}'.format(k, np.mean(v), np.var(v)))
                            print('\t{}: {:5f}\t{:8f}'.format(k, np.mean(v), np.var(v)), end="")
                        f.write('\n')
                        print()

print("一共运行{:.3f}min".format((time.time() - begin_time) / 60))
