# Age Estimation

This project includes data preparation, model training, evaluation and plotting tools to train models to estimate age from face pictures.
The datasets used for training are UTK-Face, AgeDB and IMDB-Wiki.

## Quick Start

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Preprocess datasets

Preprocessing pipeline for AgeDB, ImDB, Wiki and UTK-Face datasets. Refercences, download links and licences are given in the [Datasets](#datasets) section.
Datasets will be saved in /data/{split}_{dataset}.csv .

```bash
python -m preprocess_datasets
```

Options:

```bash
  -h, --help            show this help message and exit
  --dataset {all,AgeDB,UTKFace,Wiki,IMDb}
                        Dataset to prepare (default: AgeDB)
  --size SIZE           Size to which images will be resized (default: 224)
  --data_dir DATA_DIR   Path to the data directory containing AgeDB (default: ../Data/Age)
  --output_dir OUTPUT_DIR
                        Path to the output directory for processed CSVs (default: ./data)
  --dry_run             If set, will not write files but will log actions (default: False)
  --children            If set, will only process images of children (ages 0-16) (default: False)
```

### Train a single model

Pipeline for training models from /models on datasets in /data.
When saved, the weights which gave the best performances can be found in /output/{model}/seed-{seed}_dataset-{dataset}_size-{input_size}_weights-{weights_source}_{"_unfreeze-{self.opt.unfreeze_epoch}" if freezed else "_freezed-False"}_criterion-{criterion}_opt-{optimizer}_headlr-{head_lr}_backbonelr-{backbone_lr}_decay-{weight_decay}_bs-{batch_size}_dropout-{dropout_rate}_aug-{data_augmentation}_scheduler-{scheduler}" .

```bash
python -m train
```

#### Execution parameters

```bash
  -h, --help            show this help message and exit
  --output_dir OUTPUT_DIR
                        Directory to save checkpoints and logs
  --seed SEED           Random seed for reproducibility
  --device {cuda,cpu}
  --resume              Resume training from previous state
  --no_model_save       Disable model saving
  --num_workers NUM_WORKERS
                        Number of workers for data loading (default: 4)
  --use_amp             Enable Automatic Mixed Precision (AMP)
  --early_stopping_patience EARLY_STOPPING_PATIENCE
                        Number of epochs to wait for improvement before early stopping
  --epochs EPOCHS       Number of epochs to train (default: 100)
```

#### Dataset parameters

```bash
  --dataset {agedb,utkface,imdb,wiki}
                        Dataset name (default: agedb)
  --input_size INPUT_SIZE
                        Input size for the images (default: 224)
  --batch_size BATCH_SIZE
                        Batch size for training (default: 32)
```

#### Model definition parameters

```bash
  --model {vgg11,vgg13,vgg16,vgg19,resnet18,resnet34,resnet50,efficientnet,mobilenet,mobilefacenet}
                        Model architecture to use (default: vgg16)
  --pretrained          Use pretrained weights for the model
  --weights_source {imagenet,custom}
                        Source of pretrained weights (default: imagenet)
  --freezed             Freeze the convolutional layers of the model
  --unfreeze_epoch UNFREEZE_EPOCH
                        Epoch to unfreeze backbone (-1 disables mid-training unfreeze)
  --head_lr HEAD_LR     Learning rate for model head
  --backbone_lr BACKBONE_LR
                        Learning rate for backbone parameters
  --dropout_rate DROPOUT_RATE
                        Dropout rate for the model head
```

#### Loss criterion and backpropagation parameters

```bash
  --criterion {l1,mse,huber}
                        Loss criterion to use (default: l1)
  --optimizer {adam,sgd,adamw}
                        Optimizer to use (default: adam)
  --max_grad_norm MAX_GRAD_NORM
                        Max gradient norm clipping (0 to disable)
```

#### Scheduler parameters

```bash
  --scheduler {cosine_annealing,reduce_on_plateau}
                        Learning rate scheduler to use (default: cosine)
  --lr_factor LR_FACTOR
                        Factor by which to reduce learning rate (default: 0.1)
  --lr_patience LR_PATIENCE
                        Number of epochs to wait for improvement before reducing learning rate (default: 10)
```

#### Regularization parameters

```bash
  --weight_decay WEIGHT_DECAY
                        Weight decay regularization
  --data_augmentation   Apply data augmentation
```

### Evaluate a model

Script to evaluate models trained with the pipeline above on the test dataset.

```bash
python -m test
```

Options:

```bash
  -h, --help            show this help message and exit
  --device {cuda,cpu}   Device to use for evaluation.
  --split {Test,Val,Train}
                        Data split to evaluate on.
  --state_dict_dir STATE_DICT_DIR
                        Path or output directory containing the model weights (.pth).
  --plot                If set, will generate and save the error profile plot.
```

### Plot a loss curve

Plots the curves corresponding to all log.csv file located in the specified directory.

```bash
python -m plot_loss
```

Options:

```bash
  -h, --help  show this help message and exit
  --dir DIR   Directory containing log csv files and where the loss curve images will be saved.
```

### Run hyperparameter optimization using optuna

Runs Hyperparameter Optimization with Optuna on desired model and dataset.

```bash
python -m run_HPO
```

#### Study definition parameters

```bash
  --n_trials N_TRIALS   Number of Optuna trials
  --optuna_seed OPTUNA_SEED
                        Random seed for reproducibility
  --study_name STUDY_NAME
  --storage STORAGE
  --log_dir LOG_DIR
  --resume_study        Resume an existing Optuna study
  --pruner {hyperband,median,none}
                        Pruner type for Optuna
```

#### Training parameter ranges

```bash
  --range_dataset RANGE_DATASET
                        Datasets to search over
  --range_input_size RANGE_INPUT_SIZE
                        Input image sizes to search over
  --range_batch_size RANGE_BATCH_SIZE
                        Discrete batch sizes
  --range_model RANGE_MODEL
                        Backbone model options
  --range_weights_source RANGE_WEIGHTS_SOURCE
                        Weight source options
  --range_unfreeze_epoch RANGE_UNFREEZE_EPOCH
                        Epochs to unfreeze backbone
  --range_head_lr RANGE_HEAD_LR
                        'Min, Max' bounds for learning rate
  --range_backbone_lr RANGE_BACKBONE_LR
                        'Min, Max' bounds for backbone learning rate
  --range_dropout_rate RANGE_DROPOUT_RATE
                        'Min, Max, Step' for dropout
  --range_criterion RANGE_CRITERION
                        Loss function options
  --range_optimizer RANGE_OPTIMIZER
                        Optimizers to search over
  --range_scheduler RANGE_SCHEDULER
                        Learning rate scheduler options
  --range_lr_factor RANGE_LR_FACTOR
                        Learning rate factor range
  --range_lr_patience RANGE_LR_PATIENCE
                        Scheduler patience range
  --range_weight_decay RANGE_WEIGHT_DECAY
                        Weight decay range
```

#### Arguments for fixing specific training parameters

```bash
  --output_dir OUTPUT_DIR
                        Directory to save checkpoints and logs
  --seed SEED           Random seed for reproducibility
  --device {cuda,cpu}
  --resume              Resume training from previous state
  --no_model_save       Disable model saving
  --num_workers NUM_WORKERS
                        Number of workers for data loading (default: 4)
  --use_amp             Enable Automatic Mixed Precision (AMP)
  --early_stopping_patience EARLY_STOPPING_PATIENCE
                        Number of epochs to wait for improvement before early stopping
  --epochs EPOCHS       Number of epochs to train (default: 100)
  --dataset {agedb,utkface,imdb,wiki}
                        Dataset name (default: agedb)
  --input_size INPUT_SIZE
                        Input size for the images (default: 224)
  --batch_size BATCH_SIZE
                        Batch size for training (default: 32)
  --model {vgg11,vgg13,vgg16,vgg19,resnet18,resnet34,resnet50,efficientnet,mobilenet,mobilefacenet}
                        Model architecture to use (default: vgg16)
  --pretrained          Use pretrained weights for the model
  --weights_source {imagenet,custom}
                        Source of pretrained weights (default: imagenet)
  --freezed             Freeze the convolutional layers of the model
  --unfreeze_epoch UNFREEZE_EPOCH
                        Epoch to unfreeze backbone (-1 disables mid-training unfreeze)
  --head_lr HEAD_LR     Learning rate for model head
  --backbone_lr BACKBONE_LR
                        Learning rate for backbone parameters
  --dropout_rate DROPOUT_RATE
                        Dropout rate for the model head
  --criterion {l1,mse,huber}
                        Loss criterion to use (default: l1)
  --optimizer {adam,sgd,adamw}
                        Optimizer to use (default: adam)
  --max_grad_norm MAX_GRAD_NORM
                        Max gradient norm clipping (0 to disable)
  --scheduler {cosine_annealing,reduce_on_plateau}
                        Learning rate scheduler to use (default: cosine)
  --lr_factor LR_FACTOR
                        Factor by which to reduce learning rate (default: 0.1)
  --lr_patience LR_PATIENCE
                        Number of epochs to wait for improvement before reducing learning rate (default: 10)
  --weight_decay WEIGHT_DECAY
                        Weight decay regularization
  --data_augmentation   Apply data augmentation
```

### Analyze HPO results

Analyze Optuna Trial CSV Logs and displays :

- Best configurations
- Categorical and discrete parameter summary
- Statistical parameter importance and parameter recommandations
- Prune propensity analysis (parameters triggering pruning)
- Joint VAD weight vector analysis

```bash
python -m analyze_HPO
```

Options:

```bash
  -h, --help            show this help message and exit
  --csv_path [CSV_PATH]
                        Optional path to trial CSV file
  --search_dir SEARCH_DIR
                        Directory to search if csv_path is not specified
  --top_k TOP_K         Number of top trials to display
  --save                Save text report of the analysis output
  --output_dir OUTPUT_DIR
                        Directory where saved report files are stored
```

## Implement and Evaluate cascaded pipeline

Implement and evaluate a cascaded pipeline comprising a model trained on whole dataset and another trained on children-specific subset of dataset, based on Antipov, G., Baccouche, M., Berrani, S.-A., & Dugelay, J.-L. (2016). Apparent Age Estimation from Face Images Combining General and Chidlren-Specialized Deep Learning Models. In _IEEE Conference on Computer Vision and Pattern Recognition Workshops_ (pp. 801-809).

```bash
python -m test_cascaded.py
```

Options:

```bash
  -h, --help            show this help message and exit
  --dataset DATASET     Name of the dataset.
  --general_path GENERAL_PATH
                        Path to state dict of general model.
  --child_path CHILD_PATH
                        Path to state dict of child model.
  --split {Test,Val,Train}
                        Dataset split.
  --device {cuda,cpu}
  --plot                Generate and save error profile plot.
```


## Repository Layout

- `data/`: untracked, store the dataset csvs generated with /src/data/prepare_datasets.py here
- `models/`: model architectures for age estimation
- `output/`: training logs and model weights
- `src/data/`: data preparation and preprocessing
- `src/evaluation/`: evaluation script
- `src/plot/`: plotting script
- `src/training/`: training scripts
- `src/utils/`: shared dataset and utility modules

## Datasets

### AgeDB

- Source: Moschoglou, S., Papaioannou, A., Sagonas, C., Deng, J., Kotsia, I., & Zafeirou, S. (2017). Agedb: the first manually collected, in-the-wild age database, In _Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition Workshop_(pp. 51-59)
- Available at: [https://ibug.doc.ic.ac.uk/resources/agedb/](https://ibug.doc.ic.ac.uk/resources/agedb/)
- Licence: Available for non-commercial research purposes only

### UTKFace

- Source: Zhifei, Z., Yang, S., & Qi, H. (2017). Age Progression/Regression by Conditional Adversarial Autoencoder. In _IEEE Conference on Computer Vision and Pattern Recognition_ (pp.5810-5818)
- Available at: [https://susanqq.github.io/UTKFace/](https://susanqq.github.io/UTKFace/)
- Licence: Available for non-commercial research purposes only

### IMDb-Wiki

- Source: Rothe, R., Timofte, R., & Van Gool, L. (2018). Deep expectation of real and apparent age from a single image without facial landmarks. _International Journal of Computer Vision, 126(2)_, 144-157.
- Available at: [https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/)
- Licence: Available for academic research purposes only
