import os
import glob
import itertools
import json
import pickle
import torch
import numpy as np
import torch.nn.functional as F


class fMRIDataset:
    def __init__(
        self,
        data_path,
        adap_subject=None,
        subjects=None,
        train=True,
        time_window=[0, 1.0],
        classes=None,
        pictures=None,
        image_texts_path=None,
        image_embedding_path=None,
        vae_latent_path=None,
    ):
        self.data_path = data_path
        self.train = train

        self.subject_list = os.listdir(data_path + "/Preprocessed/")

        self.subjects = self.subject_list if subjects is None else subjects
        self.n_sub = len(self.subjects)
        self.time_window = time_window
        self.n_cls = 720 if train else 100
        self.classes = classes
        self.pictures = pictures
        self.image_texts_path = image_texts_path
        self.adap_subject = adap_subject
        self.modal = "fmri"

        assert any(sub in self.subject_list for sub in self.subjects)

        self.data, self.labels, self.text, self.img = self.load_data()

        self.subject_data_lens = [data.shape[0] for data in self.data]
        self.cumulative_data_lens = [0] + list(itertools.accumulate(self.subject_data_lens))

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

        print("fmri:", self.has_siglip_tokens, self.has_vae_latents)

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

        img_directory_training = self.data_path + "/images/training_images/"
        img_directory_test = self.data_path + "/images/test_images/"

        train_class_names = sorted(
            [
                d
                for d in os.listdir(img_directory_training)
                if os.path.isdir(os.path.join(img_directory_training, d))
            ]
        )
        self.train_class_names = train_class_names

        if not self.train:
            assert len(train_class_names) == 720, (
                f"Expected 720 training classes, got {len(train_class_names)}"
            )
            self.class_name_to_global_id = {name: i for i, name in enumerate(train_class_names)}
            self.global_id_to_class_name = {i: name for name, i in self.class_name_to_global_id.items()}

        directory = img_directory_training if self.train else img_directory_test

        img_directory = img_directory_training if self.train else img_directory_test
        all_folders = [d for d in os.listdir(img_directory) if os.path.isdir(os.path.join(img_directory, d))]
        all_folders.sort()

        images = [
            os.path.join(os.path.join(img_directory, folder), img)
            for folder in all_folders
            for img in sorted(os.listdir(os.path.join(img_directory, folder)))
            if img.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

        dirnames = [d for d in os.listdir(directory) if os.path.isdir(os.path.join(directory, d))]
        dirnames.sort()

        if self.classes is not None:
            dirnames = [dirnames[i] for i in self.classes]

        if not self.train:
            split_class_global_ids = []
            for cname in dirnames:
                if cname not in self.class_name_to_global_id:
                    raise ValueError(f"Class '{cname}' not found in training_images mapping.")
                split_class_global_ids.append(self.class_name_to_global_id[cname])

        image_caption_map = {}
        print("Begin to construct the image captions.")
        if self.image_texts_path and os.path.exists(self.image_texts_path):
            try:
                with open(self.image_texts_path, "r", encoding="utf-8") as fcap:
                    print("loading captions:", self.image_texts_path)
                    for line in fcap:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        ipath = obj.get("image")
                        caption = obj.get("text")
                        if ipath and caption:
                            image_caption_map[ipath] = caption
                            image_caption_map[os.path.abspath(ipath)] = caption
            except Exception as e:
                print(f"Failed loading image_texts captions: {e}")
        if image_caption_map:
            for ipath in images:
                abs_ipath = os.path.abspath(ipath)
                caption = image_caption_map.get(ipath) or image_caption_map.get(abs_ipath)

                if not caption:
                    fname = os.path.basename(ipath)
                    for k, v in image_caption_map.items():
                        if os.path.basename(k) == fname:
                            caption = v
                            break
                else:
                    category = os.path.basename(os.path.dirname(ipath))
                    caption = f"This picture is {category}"
                texts.append(caption)
            if len(texts) != len(images):
                print(f"Warning: caption count {len(texts)} != image count {len(images)}")
        else:
            for dir in dirnames:
                texts.append(f"{dir}")
        print(f"Total images: {len(images)}, Total texts: {len(texts)}")

        for subject in self.subjects:
            if self.train:
                file_name = "train_responses.pkl"
            else:
                if subject == self.adap_subject or self.adap_subject is None:
                    file_name = "test_responses.pkl"
                else:
                    continue

            file_path = os.path.join(self.data_path, "Preprocessed", subject, file_name)

            with open(file_path, "rb") as file:
                data = pickle.load(file)
                preprocessed_eeg_data = torch.from_numpy(data).float().detach()

                preprocessed_eeg_data = preprocessed_eeg_data.view(-1, *preprocessed_eeg_data.shape[1:])

                if self.train:
                    n_classes, samples_per_class = 720, 12
                    subject_data = []
                    subject_labels = []

                    for i in range(n_classes):
                        start_index = i * samples_per_class
                        preprocessed_eeg_data_class = preprocessed_eeg_data[
                            start_index : start_index + samples_per_class
                        ]
                        labels = torch.full((samples_per_class,), i, dtype=torch.long).detach()
                        subject_data.append(preprocessed_eeg_data_class)
                        subject_labels.append(labels)

                    data_tensor = torch.cat(subject_data, dim=0).view(-1, *subject_data[0].shape[2:])
                    label_tensor = torch.cat(subject_labels, dim=0)
                else:
                    n_classes, samples_per_class = 100, 1
                    subject_data = []
                    subject_labels = []

                    for i in range(n_classes):
                        if self.classes is not None and i not in self.classes:
                            continue

                        start_index = i * samples_per_class
                        preprocessed_eeg_data_class = preprocessed_eeg_data[
                            start_index : start_index + samples_per_class
                        ]
                        preprocessed_eeg_data_class = torch.mean(preprocessed_eeg_data_class.squeeze(0), 0)

                        labels = torch.full((samples_per_class,), i, dtype=torch.long).detach()

                        subject_data.append(preprocessed_eeg_data_class.unsqueeze(0))
                        subject_labels.append(labels)

                    data_tensor = torch.cat(subject_data, dim=0)
                    label_tensor = torch.cat(subject_labels, dim=0)

                data_list.append(data_tensor)
                label_list.append(label_tensor)

        if self.train:
            for i in range(len(self.subjects)):
                print(
                    f"Data list length: {len(data_list[i])}, label list length: {len(label_list[i])}, "
                    f"text length: {len(texts)}, image length: {len(images)}"
                )
        else:
            print(
                f"Data list length: {len(data_list[0])}, label list length: {len(label_list[0])}, "
                f"text length: {len(texts)}, image length: {len(images)}"
            )

        return data_list, label_list, texts, images

    def __getitem__(self, index):
        subject_idx = None
        for i, cum_len in enumerate(self.cumulative_data_lens[1:]):
            if index < cum_len:
                subject_idx = i
                break
        subject_offset = index - self.cumulative_data_lens[subject_idx]

        x = self.data[subject_idx][subject_offset]
        label = self.labels[subject_idx][subject_offset]
        subject_id = self.subjects[subject_idx]

        target_length = 7000
        if x.shape[0] < target_length:
            padding_size = target_length - x.shape[0]
            x = F.pad(x, (0, padding_size), value=0)
        elif x.shape[0] > target_length:
            x = x[:target_length]

        index_n_sub_train = self.n_cls * 12 * 1

        index_n_sub_test = self.n_cls * 1

        if self.train:
            text_index = (subject_offset % index_n_sub_train) // (12 * 1)
            img_index = (subject_offset % index_n_sub_train) // 1
        else:
            text_index = (subject_offset % index_n_sub_test) // 1
            img_index = (subject_offset % index_n_sub_test) // 1

        text = self.text[text_index]
        img = self.img[img_index]

        siglip_tokens = self._get_siglip_tokens_by_index(index)
        vae_latents = self._get_vae_tokens_by_index(index)

        if self.has_siglip_tokens or self.has_vae_latents:
            return x, label, text, img, siglip_tokens, vae_latents, "fmri"
        else:
            return x, label, text, img

    def __len__(self):
        return sum(self.subject_data_lens)
