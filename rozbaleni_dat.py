from tkinter.filedialog import Open

import numpy as np
import matplotlib.pyplot as plt
import pickle


#
# Replace with your filepath to VRTY_student.pkl file, use r prefix for windows filesystem as below
path_to_pickle_file = 'C:/Users/Peťas/Documents/GitHub/ZAPG/SEMESTRALKA/VRTY_student.pkl'
     

# Load the dictionary stored in VRTY_student.pkl
with open(path_to_pickle_file, 'rb') as pickle_file:
    load = pickle.load(pickle_file)
     

# Unpack the dictionary
train_dataset = load['train_data']
train_labels = load['train_labels']
eval_dataset = load['eval_data']
#     
#
print(f'train_dataset is a {type(train_dataset[0,0])}  array of shape  {train_dataset.shape} with corresponding train_labels, a {type(train_labels[0])} array of length {train_labels.shape}. eval_dataset is an array of the same structure as train_dataset with shape {eval_dataset.shape}.')
#     
#fig, axs = plt.subplots(2, 2, figsize=(10, 8))
#
#axs[0, 0].plot(train_dataset[0, 0, :])
#axs[0, 0].set_title('Channel 1')
#
#axs[0, 1].plot(train_dataset[0, 1, :])
#axs[0, 1].set_title('Channel 2')
#
#axs[1, 0].plot(train_dataset[0, 2, :])
#axs[1, 0].set_title('Channel 3')
#
#axs[1, 1].plot(train_dataset[0, 3, :])
#axs[1, 1].set_title('Channel 4')
#
#fig.text(0.52, -0.02, 'Time', ha='center', va='center', size = 16)
#fig.text(-0.02, 0.5, 'Signal', ha='center', va='center', rotation='vertical', size = 16)
#
#fig.suptitle('One data sample', fontsize=20)
## Adjust layout to prevent overlap of titles and labels
#plt.tight_layout()
#
## Show the plot
#plt.show()







## Základní informace o datech
#print("INFORMACE O DATASETU")
#print("--------------------")
#print(f"Trénovací data: {train_dataset.shape}")
#print(f"Štítky: {train_labels.shape}")
#print(f"Evaluační data: {eval_dataset.shape}")
#
## Výpis krátké ukázky
#print("\nUKÁZKA DAT")
#print("----------")
#
## Počet zobrazených vzorků
#num_samples = 2
#
#for i in range(num_samples):
#    print(f"\nVzorek {i + 1}")
#    print(f"Štítek: {train_labels[i]}")
#
#    for channel in range(train_dataset.shape[1]):
#        print(f"Kanál {channel + 1}:")
#        print(np.round(train_dataset[i, channel, :6000], 3))
#

# Cesta k výstupnímu textovému souboru
output_file = 'C:/Users/Peťas/Documents/GitHub/ZAPG/SEMESTRALKA/ukazka_dat.txt'

# Zápis dat do textového souboru
with open(output_file, 'w', encoding='utf-8') as file:

    # Základní informace o datech
    file.write("INFORMACE O DATASETU\n")
    file.write("--------------------\n")
    file.write(f"Trénovací data: {train_dataset.shape}\n")
    file.write(f"Štítky: {train_labels.shape}\n")
    file.write(f"Evaluační data: {eval_dataset.shape}\n")

    # Ukázka dat
    file.write("\nUKÁZKA DAT\n")
    file.write("----------\n")

    # Počet zobrazených vzorků
    num_samples = 2

    for i in range(num_samples):
        file.write(f"\nVzorek {i + 1}\n")
        file.write(f"Štítek: {train_labels[i]}\n")

        for channel in range(train_dataset.shape[1]):
            file.write(f"\nKanál {channel + 1}:\n")
            file.write(
                np.array2string(
                    np.round(train_dataset[i, channel, :6000], 3),
                    separator=', ',
                    max_line_width=120
                )
            )
            file.write("\n")

print(f"Data byla úspěšně uložena do souboru:\n{output_file}")
