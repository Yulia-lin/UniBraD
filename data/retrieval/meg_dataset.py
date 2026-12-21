import os
import glob
import torch
import numpy as np
from unified_model.data.signals import read_signal


class MEGDataset:
    def __init__(
        self,
        data_path,
        adap_subject=None,
        subjects=None,
        train=True,
        time_window=[0, 1.0],
        classes=None,
        pictures=None,
        image_embedding_path=None,
        vae_latent_path=None,
    ):
        self.data_path = data_path
        self.train = train
        self.subject_list = os.listdir(data_path)
        self.subjects = self.subject_list if subjects is None else subjects
        self.n_sub = len(self.subjects)
        self.time_window = time_window
        self.n_cls = 1654 if train else 200
        self.classes = classes
        self.pictures = pictures
        self.adap_subject = adap_subject

        self.data, self.labels, self.text, self.img = self.load_data()
        self.data = self.extract_eeg(self.data, time_window)

        self.feat_dir = image_embedding_path
        self.vae_latent_dir = vae_latent_path if vae_latent_path is not None else image_embedding_path

        self.has_siglip_tokens = False
        self.has_vae_latents = False

        self._siglip_arrs = None
        self._siglip_part_size = None
        self._siglip_num_tokens = None
        self._siglip_dim_tokens = None
        self._siglip_cur_part_id = None
        self._siglip_cur_arr = None

        self._vae_part_files = None
        self._vae_part_size = None
        self._vae_num_tokens = None
        self._vae_dim_tokens = None
        self._vae_cur_part_id = None
        self._vae_cur_arr = None

        if self.feat_dir is not None:
            self._init_siglip_reader(self.feat_dir)

        if self.vae_latent_dir is not None:
            self._init_vae_reader(self.vae_latent_dir)

    def _init_siglip_reader(self, feat_dir: str):
        split_prefix = "train" if self.train else "test"
        pattern = os.path.join(feat_dir, f"{split_prefix}_image_tokens_siglip_shard0*.npy")
        part_files = sorted(glob.glob(pattern))

        if len(part_files) == 0:
            print(f"[fMRIDataset] Warning: No SigLIP token files found at {pattern}")
            return

        self._siglip_arrs = [np.load(f, mmap_mode="r") for f in part_files]
        self._siglip_part_size = self._siglip_arrs[0].shape[0]
        self._siglip_num_tokens = self._siglip_arrs[0].shape[1]
        self._siglip_dim_tokens = self._siglip_arrs[0].shape[2]
        self.has_siglip_tokens = True

        total_cap = 0
        for file in self._siglip_arrs:
            total_cap += len(file)
        print(f"[SigLIP] Found {total_cap} data.")
        if len(self) > total_cap:
            print(f"[fMRIDataset] Warning: dataset length {len(self)} > SigLIP capacity {total_cap}")

        print(
            f"[SigLIP] Found {len(part_files)} shards, "
            f"part_size={self._siglip_part_size}, "
            f"tokens={self._siglip_num_tokens}, dim={self._siglip_dim_tokens}"
        )

    def _get_siglip_tokens_by_index(self, global_idx: int) -> np.ndarray:
        if not self.has_siglip_tokens:
            return None

        part_id = global_idx // self._siglip_part_size
        local_idx = global_idx % self._siglip_part_size

        return self._siglip_arrs[part_id][local_idx]

    def _init_vae_reader(self, feat_dir: str):
        split_prefix = "train" if self.train else "test"

        pattern = os.path.join(feat_dir, f"{split_prefix}_image_vae_latents_float32_shard0*.npy")

        part_files = sorted(glob.glob(pattern))

        if len(part_files) == 0:
            print(f"[fMRIDataset] Warning: No VAE latent files found at {pattern}")
            return

        self._vae_part_files = [np.load(f, mmap_mode="r") for f in part_files]
        self._vae_part_size = self._vae_part_files[0].shape[0]
        self._vae_num_tokens = self._vae_part_files[0].shape[1]
        self._vae_dim_tokens = self._vae_part_files[0].shape[2]

        self.has_vae_latents = True

        total_cap = 0
        for file in self._vae_part_files:
            total_cap += len(file)
        print(f"[VAE] Found {total_cap} data.")

        if len(self) > total_cap:
            print(f"[fMRIDataset] Warning: dataset length {len(self)} > VAE capacity {total_cap}")

        print(
            f"[VAE] Found {len(part_files)} shards, "
            f"part_size={self._vae_part_size}, "
            f"tokens={self._vae_num_tokens}, dim={self._vae_dim_tokens}"
        )

    def _get_vae_tokens_by_index(self, global_idx: int) -> np.ndarray:
        if not self.has_vae_latents:
            return None

        part_id = global_idx // self._vae_part_size
        local_idx = global_idx % self._vae_part_size
        return self._vae_part_files[part_id][local_idx]

    def load_data(self):
        data_list = []
        label_list = []
        texts = []
        images = []

        if os.path.isdir(os.path.join(self.data_path, "training_images")):
            img_directory_training = os.path.join(self.data_path, "training_images")
        else:
            img_directory_training = os.path.normpath(
                os.path.join(self.data_path, "..", "THINGS", "training_images")
            )

        if os.path.isdir(os.path.join(self.data_path, "test_images")):
            img_directory_test = os.path.join(self.data_path, "test_images")
        else:
            img_directory_test = os.path.normpath(os.path.join(self.data_path, "..", "THINGS", "test_images"))

        directory = img_directory_training if self.train else img_directory_test

        dirnames = [d for d in os.listdir(directory) if os.path.isdir(os.path.join(directory, d))]
        dirnames.sort()

        if self.classes is not None:
            dirnames = [dirnames[i] for i in self.classes]

        for dir in dirnames:
            new_description = f"This picture is {dir}"
            texts.append(new_description)

        img_directory = img_directory_training if self.train else img_directory_test
        all_folders = [d for d in os.listdir(img_directory) if os.path.isdir(os.path.join(img_directory, d))]
        all_folders.sort()

        images = []
        for folder in all_folders:
            folder_path = os.path.join(img_directory, folder)
            all_images = [
                img for img in os.listdir(folder_path) if img.lower().endswith((".png", ".jpg", ".jpeg"))
            ]
            all_images.sort()
            images.extend(os.path.join(folder_path, img) for img in all_images)

        print("self.subjects", self.subjects)
        print("adap_subject", self.adap_subject)
        for subject in self.subjects:
            if self.train:
                if subject == self.adap_subject:
                    continue
                file_name = "preprocessed_meg_training.pkl"
                file_path = os.path.join(self.data_path, subject, file_name)

                data = read_signal(file_path)
                preprocessed_eeg_data = torch.from_numpy(data["meg_data"]).float().detach()
                print(preprocessed_eeg_data.shape)
                times = torch.from_numpy(data["times"]).detach()
                ch_names = data["ch_names"]

                n_classes = 1654
                samples_per_class = 12

                for i in range(n_classes):
                    start_index = i * samples_per_class
                    preprocessed_eeg_data_class = preprocessed_eeg_data[
                        start_index : start_index + samples_per_class
                    ]
                    labels = torch.full((samples_per_class,), i, dtype=torch.long).detach()
                    data_list.append(preprocessed_eeg_data_class)
                    label_list.append(labels)

            else:
                if subject == self.adap_subject or self.adap_subject is None:
                    file_name = "preprocessed_meg_test.pkl"
                    file_path = os.path.join(self.data_path, subject, file_name)

                    data = read_signal(file_path)
                    preprocessed_eeg_data = torch.from_numpy(data["meg_data"]).float().detach()
                    times = torch.from_numpy(data["times"]).detach()
                    ch_names = data["ch_names"]
                    n_classes = 200
                    samples_per_class = 12

                    for i in range(n_classes):
                        if self.classes is not None and i not in self.classes:
                            continue
                        start_index = i * samples_per_class
                        preprocessed_eeg_data_class = preprocessed_eeg_data[
                            start_index : start_index + samples_per_class
                        ]
                        labels = torch.full((samples_per_class,), i, dtype=torch.long).detach()

                        preprocessed_eeg_data_class = torch.mean(preprocessed_eeg_data_class, 0)

                        data_list.append(preprocessed_eeg_data_class)
                        label_list.append(labels)
                else:
                    continue

        if self.train:
            data_tensor = torch.cat(data_list, dim=0).view(-1, *data_list[0].shape[1:])
            label_tensor = torch.cat(label_list, dim=0)
        else:
            data_tensor = torch.cat(data_list, dim=0).view(-1, *data_list[0].shape)
            label_tensor = torch.cat(label_list, dim=0)[::12]

        self.times = times
        self.ch_names = ch_names

        print(
            f"Data tensor shape: {data_tensor.shape}, label tensor shape: {label_tensor.shape}, "
            f"text length: {len(texts)}, image length: {len(images)}"
        )

        return data_tensor, label_tensor, texts, images

    def extract_eeg(self, eeg_data, time_window):
        start, end = time_window
        indices = (self.times >= start) & (self.times <= end)
        extracted_data = eeg_data[..., indices]
        return extracted_data

    def __getitem__(self, index):
        x = self.data[index]
        label = self.labels[index]

        if self.pictures is None:
            if self.classes is None:
                index_n_sub_train = self.n_cls * 12 * 1

                index_n_sub_test = self.n_cls * 1 * 1
            else:
                index_n_sub_test = len(self.classes) * 1 * 12
                index_n_sub_train = len(self.classes) * 12 * 1

            if self.train:
                text_index = (index % index_n_sub_train) // (12 * 1)
            else:
                text_index = (index % index_n_sub_test) // (1)

            if self.train:
                img_index = (index % index_n_sub_train) // (1)
            else:
                img_index = (index % index_n_sub_test) // (1)
        else:
            if self.classes is None:
                index_n_sub_train = self.n_cls * 1 * 1
                index_n_sub_test = self.n_cls * 1 * 12
            else:
                index_n_sub_test = len(self.classes) * 1 * 12
                index_n_sub_train = len(self.classes) * 1 * 1

            if self.train:
                text_index = (index % index_n_sub_train) // (1)
            else:
                text_index = (index % index_n_sub_test) // (1)

            if self.train:
                img_index = (index % index_n_sub_train) // (1)
            else:
                img_index = (index % index_n_sub_test) // (1)

        text = self.text[text_index]

        if self.train:
            img = self.img[img_index]
            siglip_tokens = self._get_siglip_tokens_by_index(img_index)
            vae_latents = self._get_vae_tokens_by_index(img_index)
        else:
            img = self.img[::12][img_index]
            img_index = img_index * 12

            siglip_tokens_all = [
                self._get_siglip_tokens_by_index(i) for i in range(img_index, img_index + 12)
            ]
            siglip_tokens = np.mean(siglip_tokens_all, axis=0)
            vae_latents_all = [self._get_vae_tokens_by_index(i) for i in range(img_index, img_index + 12)]
            vae_latents = np.mean(vae_latents_all, axis=0)

        return x, label, text, img, siglip_tokens, vae_latents, "meg"

    def __len__(self):
        return self.data.shape[0]
