import numpy as np
import os, sys
import shutil
import time

os.chdir(sys.path[0])


def run_code(dataset, epochs, co, o, crite, hidden):
    begin_time = time.time()
    k_times = 10
    result_dict = {}
    seeds = np.arange(20)
    level_dict = {'node': ['unbiased', '0.4', '0.6', '0.8'], 'struc': ['0.4', '0.6', '0.8']}
    save_file_name = f'pua_result_{dataset}_{co}_{o}_{crite}_{hidden}'
    if os.path.exists(save_file_name) == True:
        shutil.rmtree(save_file_name)
    os.makedirs(save_file_name)

    for bias_type in ['node', 'struc']:  #
        for level in level_dict[bias_type]:  #
                for k in range(k_times):
                    os.system(
                        f'python main.py'
                        f' --dataset {dataset}'
                        f' --hidden {hidden}'
                        f' --co {co}'
                        f' --o {o}'
                        f' --save_file_name {save_file_name}'
                        f' --use_scheduler False'
                        f' --epochs {epochs}'
                        f' --seed {int(seeds[k] * 10)}'
                        f' --bias_type {bias_type}'
                        f' --level {level}'
                        f' --save_result True'
                        f' --crite {crite}'
                    )
                # 统计结果
                with open(f'./{save_file_name}/{dataset}_{bias_type}_{level}.result', 'r') as f:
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
    with open(f'./{save_file_name}/{dataset}.meanresult', 'w') as f:
        for key, value in result_dict.items():
            f.write('{}'.format(key))
            print('{}'.format(key), end="")
            for k, v in value.items():
                f.write('\t{}: {:5f}\t{:8f}'.format(k, np.mean(v), np.var(v)))
                print('\t{}: {:5f}\t{:8f}'.format(k, np.mean(v), np.var(v)), end="")
            f.write('\n')
            print()

    print("一共运行{:.3f}min".format((time.time() - begin_time) / 60))


if __name__ == '__main__':
    b_time = time.time()
    dataset = 'Cora'
    epochs = 200
    co = [0.8]
    o = [0.1]
    crite = ['loss']
    hidden = [64]
    for cri in crite:
        for k in range(len(o)):
            for hid in hidden:
                run_code(dataset, epochs, co[k], o[k], cri, hid)
    print("一共运行{:.3f}min".format((time.time() - b_time) / 60))
