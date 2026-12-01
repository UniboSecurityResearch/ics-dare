<!-- 
   Copyright 2020 Lujo Bauer, Clement Fung

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.

-->

Scripts write and read trained models here. Only the reference detectors below and their scaler are tracked; anything else in this folder stays local (.gitignore).
## Reference detectors (in the repository)

`swatchrono_<arch>_s<seed>/`: the 18 detectors used by the attack and purification
experiments (AE, CNN, DNN, GRU, LSTM, LIN x training seeds 7, 21, 42), trained on
SWAT-CLEAN with the chronological split by `slurm/swat_chrono_seeds.sbatch`. Each folder
holds the Keras model (`.h5`) and its training record (`.json`: `best_theta`,
`best_window`, `threshold_percentile`, `final_f1`). `SWAT-CLEAN_scaler.pkl` is the scaler
they were trained with.

Do not overwrite them: a retrained model goes to a folder with another name.
`main_train.py` rewrites the scaler file; with the same data the content is the same, so
a difference shown by `git status` after a training run means the data differ.
