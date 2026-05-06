import header
import importlib
import sys


importlib.reload(header)  # For reloading after making changes
from header import *

import manipulate
from keras.models import Sequential, Model
from keras.layers import Dense, BatchNormalization, Activation
from keras.layers import Embedding, Flatten, Multiply
from keras.layers.advanced_activations import LeakyReLU
from keras.layers import Input
from keras.optimizers import Adam

# ACTION_TABLE = {
#     "Total Length of Fwd Packet": "Total Length of Fwd Packet",
#     "Fwd Packet Length Mean": "Fwd Packet Length Mean",
#     "Bwd Packets/s": "Bwd Packets/s",
#     "Subflow Fwd Bytes": "Subflow Fwd Bytes",
# }

# ACTION_TABLE = {
#     "TotalLengthofFwdPacket": "TotalLengthofFwdPacket",
#     "FwdPacketLengthMean": "FwdPacketLengthMean",
#     "BwdPackets/s": "BwdPackets/s",
#     "SubflowFwdBytes": "SubflowFwdBytes",
#     "TotalLengthofFwdPacket": "TotalLengthofFwdPacket",
#     "FwdPacketLengthMean": "FwdPacketLengthMean",
#     "BwdPackets/s": "BwdPackets/s",
#     "SubflowFwdBytes": "SubflowFwdBytes",
#     "TotalLengthofFwdPacket": "TotalLengthofFwdPacket",
#     "FwdPacketLengthMean": "FwdPacketLengthMean",
#     "BwdPackets/s": "BwdPackets/s",
#     "SubflowFwdBytes": "SubflowFwdBytes",
# }

# ================================================================
# ISCX-2014 Features
ACTION_TABLE_ISCX_2014 = {
    "FlowDuration": "FlowDuration",
    "FlowBytes/s": "FlowBytes/s",
    "FlowPackets/s": "FlowPackets/s",
    "FwdPackets/s": "FwdPackets/s",
    "BwdPackets/s": "BwdPackets/s",
    "TotalLengthofFwdPacket": "TotalLengthofFwdPacket",
    "TotalLengthofBwdPacket": "TotalLengthofBwdPacket",
    "BwdPackets/s": "BwdPackets/s",
    "SubflowFwdBytes": "SubflowFwdBytes",
    "FwdHeaderLength": "FwdHeaderLength",
    "BwdHeaderLength": "BwdHeaderLength",
    "Down/UpRatio": "Down/UpRatio",
    "AveragePacketSize": "AveragePacketSize",
}

# ISCX-2017 Features
ACTION_TABLE_CIC_2017 = {
    "FlowDuration": "FlowDuration",
    "FlowBytes/s": "FlowBytes/s",
    "FlowPackets/s": "FlowPackets/s",
    "FwdPackets/s": "FwdPackets/s",
    "BwdPackets/s": "BwdPackets/s",
    "TotalLengthofFwdPackets": "TotalLengthofFwdPackets",
    "TotalLengthofBwdPackets": "TotalLengthofBwdPackets",
    "BwdPackets/s": "BwdPackets/s",
    "SubflowFwdBytes": "SubflowFwdBytes",
    "FwdHeaderLength": "FwdHeaderLength",
    "BwdHeaderLength": "BwdHeaderLength",
    "Down/UpRatio": "Down/UpRatio",
    "AveragePacketSize": "AveragePacketSize",
}

# ISCX-2018 Features
ACTION_TABLE_CIC_2018 = {
    "Flow Duration": "Flow Duration",
    "Flow Byts/s": "Flow Byts/s",
    "Flow Pkts/s": "Flow Pkts/s",
    "Fwd Pkts/s": "Fwd Pkts/s",
    "Bwd Pkts/s": "Bwd Pkts/s",
    "TotLen Fwd Pkts": "TotLen Fwd Pkts",
    "TotLen Bwd Pkts": "TotLen Bwd Pkts",
    "Bwd Pkts/s": "Bwd Pkts/s",
    "Subflow Fwd Byts": "Subflow Fwd Byts",
    "Fwd Header Len": "Fwd Header Len",
    "Bwd Header Len": "Bwd Header Len",
    "Down/Up Ratio": "Down/Up Ratio",
    "Pkt Size Avg": "Pkt Size Avg",
}


ACTION_LOOKUP = {i: act for i, act in enumerate(ACTION_TABLE_ISCX_2014.keys())}


class RELEVAGAN_CC(gym.Env):

    def __init__(self, IMG_SHAPE=60):

        super(RELEVAGAN_CC, self).__init__()

        self.img_shape = IMG_SHAPE
        self.latent_dim = 100
        self.num_classes = 2

        self.optimizer = Adam(0.0002, 0.5)

        # -------------------------
        # Build Generator
        # -------------------------
        self.generator = self.build_generator()

        # -------------------------
        # Build Discriminator
        # -------------------------
        self.discriminator = self.build_discriminator()
        self.discriminator.compile(
            loss=['binary_crossentropy',
                  'binary_crossentropy',
                  'binary_crossentropy'],
            optimizer=self.optimizer,
            metrics=['accuracy']
        )

        # -------------------------
        # Combined Model
        # -------------------------
        noise = Input(shape=(self.latent_dim,))
        label = Input(shape=(1,))

        img = self.generator([noise, label])

        self.discriminator.trainable = False

        valid, bot, normal = self.discriminator(img)

        self.combined = Model(
            [noise, label],
            [valid, bot, normal]
        )

        self.combined.compile(
            loss=['binary_crossentropy',
                  'binary_crossentropy',
                  'binary_crossentropy'],
            optimizer=self.optimizer
        )

    # =====================================================
    # Generator
    # =====================================================
    def build_generator(self):

        model = Sequential()
        model.add(Dense(32, activation="relu", input_dim=self.latent_dim))
        model.add(BatchNormalization(momentum=0.8))
        model.add(Dense(64, activation="relu"))
        model.add(BatchNormalization(momentum=0.8))
        model.add(Dense(128, activation="relu"))
        model.add(BatchNormalization(momentum=0.8))
        model.add(Dense(self.img_shape, activation="relu"))

        noise = Input(shape=(self.latent_dim,))
        label = Input(shape=(1,), dtype="int32")

        label_embedding = Flatten()(
            Embedding(self.num_classes, self.latent_dim)(label)
        )

        model_input = Multiply()([noise, label_embedding])
        img = model(model_input)

        return Model([noise, label], img)

    # =====================================================
    # Discriminator
    # =====================================================
    def build_discriminator(self):

        model = Sequential()
        model.add(Dense(128, input_dim=self.img_shape))
        model.add(LeakyReLU(alpha=0.2))
        model.add(BatchNormalization(momentum=0.8))
        model.add(Dense(64))
        model.add(LeakyReLU(alpha=0.2))
        model.add(BatchNormalization(momentum=0.8))
        model.add(Dense(32))
        model.add(LeakyReLU(alpha=0.2))
        model.add(BatchNormalization(momentum=0.8))

        img = Input(shape=(self.img_shape,))
        features = model(img)

        validity = Dense(1, activation="sigmoid")(features)
        bot = Dense(1, activation="sigmoid")(features)
        normal = Dense(1, activation="sigmoid")(features)

        return Model(img, [validity, bot, normal])

    # =====================================================
    # Train
    # =====================================================
    def train(self, model_components):

        X_train = model_components["X_train"]
        y_train = model_components["y_train"]
        batch_size = model_components["batch_size"]
        nb_steps = model_components["nb_steps"]

        valid = np.ones((batch_size, 1))
        fake = np.zeros((batch_size, 1))

        for step in range(nb_steps):

            # ---------------------
            #  Train Discriminator
            # ---------------------
            idx = np.random.randint(0, X_train.shape[0], batch_size)
            imgs, labels = X_train[idx], y_train[idx]

            noise = np.random.normal(0, 1, (batch_size, self.latent_dim))
            gen_imgs = self.generator.predict([noise, labels])

            d_loss_real = self.discriminator.train_on_batch(
                imgs,
                [valid, labels, 1 - labels]
            )

            d_loss_fake = self.discriminator.train_on_batch(
                gen_imgs,
                [fake, labels, 1 - labels]
            )

            # ---------------------
            #  Train Generator
            # ---------------------
            noise = np.random.normal(0, 1, (batch_size, self.latent_dim))
            sampled_labels = np.random.randint(0, self.num_classes, batch_size).reshape(-1, 1)

            g_loss = self.combined.train_on_batch(
                [noise, sampled_labels],
                [valid, sampled_labels, 1 - sampled_labels]
            )

            if step % 50 == 0:
                
                print(
                    "Step %d [D loss: %f] [G loss: %f]"
                    % (step, d_loss_real[0], g_loss[0])
                )

        return True
# =====================================================
# Wrapper Function
# =====================================================

def train_RELEVAGAN_CC(arguments, train_df, Train_df, data_cols,
                       label_cols=None, seed=1, starting_step=0):

    np.random.seed(seed)

    X_train = train_df[data_cols].values
    y_train = train_df[label_cols].values if label_cols else train_df.iloc[:, -1].values

    if len(y_train.shape) == 1:
        y_train = y_train.reshape(-1, 1)

    model_components = {
        "X_train": X_train,
        "y_train": y_train,
        "batch_size": arguments["batch_size"],
        "nb_steps": arguments["nb_steps"]
    }

    model = RELEVAGAN_CC(IMG_SHAPE=len(data_cols))

    result = model.train(model_components)

    return result
