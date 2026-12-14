import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from momentfm import MOMENTPipeline
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm
from transformers import GPT2Model, RobertaModel, RobertaTokenizer


def channels_first_to_rows(values, feature_count=4):
    """Convert [..., channel, horizon] data to rows of channel features."""
    array = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else np.asarray(values)
    if array.ndim < 2 or array.shape[-2] != feature_count:
        raise ValueError(
            f"Expected channels-first data with {feature_count} features, got {array.shape}"
        )
    return np.moveaxis(array, -2, -1).reshape(-1, feature_count)


def inverse_transform_channels_first(values, scaler):
    """Inverse a feature scaler without mixing the channel and horizon axes."""
    array = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else np.asarray(values)
    feature_count = int(scaler.n_features_in_)
    rows_shape = np.moveaxis(array, -2, -1).shape
    restored_rows = scaler.inverse_transform(
        channels_first_to_rows(array, feature_count)
    ).reshape(rows_shape)
    return np.moveaxis(restored_rows, -1, -2)


class CAMEF(nn.Module):
    def __init__(self, bert, moment, gpt, seq_len, pred_len, d, window, stride, batch_size):
        super().__init__()

        self.seq_len, self.pred_len = seq_len, pred_len
        self.window, self.stride = window, stride
        self.d = d
        self.batch_size = batch_size

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.gpt_model = GPT2Model.from_pretrained(gpt)
        self.gpt_model.drop.to(self.device)
        for layer in self.gpt_model.h:
            layer.to(self.device)
        self.gpt_model.ln_f.to(self.device)

        self.bert_model = RobertaModel.from_pretrained(bert).to(self.device)
        self.tokenizer = RobertaTokenizer.from_pretrained(bert)

        self.bert_linear = nn.Sequential(
            nn.Linear(768, 1024, bias=True),
            nn.GELU(),
            nn.Linear(1024, 768, bias=True),
            nn.ReLU(),
        ).to(self.device)

        self.moment_model = MOMENTPipeline.from_pretrained(
            pretrained_model_name_or_path=moment,
            model_kwargs={
                'task_name': 'embedding',
            },
            cache_dir=r'moment_model',
        ).to(self.device)
        self.moment_model.init()

        self.embed_project = nn.Sequential(
            nn.Linear(1024, 1024, bias=True),
            nn.GELU(),
            nn.Linear(1024, 1024, bias=True),
            nn.GELU(),
            nn.Linear(1024, 768, bias=True),
        ).to(self.device)

        self.fuse_project = nn.Sequential(
            nn.Linear(2 * 768, 1024),
            nn.GELU(),
            nn.Linear(1024, 768),
        ).to(device=self.device)

        self.output_project = nn.Sequential(
            nn.Linear(self.gpt_model.ln_f.normalized_shape[0], self.gpt_model.ln_f.normalized_shape[0], bias=True),
            nn.GELU(),
            nn.Linear(self.gpt_model.ln_f.normalized_shape[0], self.gpt_model.ln_f.normalized_shape[0], bias=True),
            nn.GELU(),
            nn.Linear(self.gpt_model.ln_f.normalized_shape[0], self.gpt_model.ln_f.normalized_shape[0], bias=True),
            nn.GELU(),
            nn.Linear(self.gpt_model.ln_f.normalized_shape[0], self.gpt_model.ln_f.normalized_shape[0], bias=True),
            nn.GELU(),
            nn.Dropout(p=0.1),
            nn.Linear(self.gpt_model.ln_f.normalized_shape[0], self.d * pred_len, bias=True),
        ).to(self.device)

        self.residual_project = nn.Sequential(
            nn.Linear(self.seq_len * self.d, self.seq_len * self.d, bias=True),
            nn.GELU(),
            nn.Linear(self.seq_len * self.d, self.seq_len * self.d, bias=True),
            nn.GELU(),
            nn.Linear(self.seq_len * self.d, 768, bias=True)
        ).to(self.device)

    def text_embedding(self, text):
        # Pool overlapping windows so RoBERTa can encode a long report.
        encoded_input = self.tokenizer(text, return_tensors='pt')['input_ids']
        embeddings = []
        start = 0
        while start < encoded_input.shape[-1]:
            tokens = encoded_input[0][start:min(start + self.window, encoded_input.shape[-1])]
            start += self.stride

            embeddings.append(
                torch.mean(
                    self.bert_model(tokens.unsqueeze(0).to(self.device)).last_hidden_state.squeeze(0), dim=0
                ).unsqueeze(0).cpu()
            )

            torch.cuda.empty_cache()
        return torch.mean(torch.cat(embeddings, dim=0), dim=0).float().to(self.device)

    def predict_batch_contrastive(self, batch_text, batch_sent_reports, batch_negative_type_reports, batch_seq):
        """Forecast from the factual text and time series.

        Counterfactual and other-type embeddings feed the contrastive loss.
        The returned modality embeddings also let xAI test each forecast input.
        """

        batch_text_embeddings = []
        for text in batch_text:
            batch_text_embeddings.append(self.bert_linear(self.text_embedding(text)).unsqueeze(0))
        batch_text_embeddings = torch.cat(batch_text_embeddings, dim=0)  # [batch_size, 768]

        batch_sent_report_embeddings = []
        for sent_reports in batch_sent_reports:
            report_embeddings = []
            for report in sent_reports:
                report_embeddings.append(self.bert_linear(self.text_embedding(report)).unsqueeze(0))
            batch_sent_report_embeddings.append(report_embeddings)
        batch_sent_report_embeddings = [torch.cat(e, dim=0) for e in batch_sent_report_embeddings]
        batch_sent_report_embeddings = torch.stack(batch_sent_report_embeddings, dim=0)  # [batch_size, 10, 768]

        batch_negative_type_report_embeddings = []
        for negative_reports in batch_negative_type_reports:
            negative_report_embeddings = []
            for negative_report in negative_reports:
                negative_report_embeddings.append(
                    self.bert_linear(self.text_embedding(negative_report)).unsqueeze(0))
            batch_negative_type_report_embeddings.append(negative_report_embeddings)
        batch_negative_type_report_embeddings = [torch.cat(e, dim=0) for e in batch_negative_type_report_embeddings]
        batch_negative_type_report_embeddings = torch.stack(batch_negative_type_report_embeddings,
                                                            dim=0)  # [batch_size, 5, 768]

        batch_seq = batch_seq.float().to(self.device)
        batch_series_embeddings = self.moment_model(x_enc=batch_seq).embeddings  # [batch_size, 1024]
        batch_series_embeddings = self.embed_project(batch_series_embeddings)  # [batch_size, 768]
        batch_series_embeddings = batch_series_embeddings + self.residual_project(
            batch_seq.reshape(-1, self.seq_len * self.d))
        batch_input_embeddings = torch.stack((batch_text_embeddings, batch_series_embeddings),
                                             dim=1)  # [batch_size, 2, 768]

        # xAI modality ablations replace this fusion with a single embedding.
        batch_input_embeddings = self.fuse_project(
            batch_input_embeddings.reshape(batch_input_embeddings.shape[0], -1))

        batch_output = self.gpt_model.drop(batch_input_embeddings).unsqueeze(1).to(self.device)
        for layer in self.gpt_model.h:
            if isinstance(batch_output, tuple):
                batch_output = batch_output[0]
            batch_output = layer(batch_output)
        batch_output = self.gpt_model.ln_f(batch_output[0])  # Final output after processing by GPT

        output_data = []
        for output in batch_output:
            output_data.append(
                self.output_project(output.reshape(1, self.gpt_model.ln_f.normalized_shape[0])).reshape(1, self.d,
                                                                                                        self.pred_len))
        output = torch.cat(output_data, dim=0)

        return (
            output, batch_output, batch_series_embeddings, batch_text_embeddings,
            batch_sent_report_embeddings, batch_negative_type_report_embeddings,
        )

    def predict_single_case(self, batch_text, batch_seq):
        """Forecast with both modalities and expose embeddings for inference and xAI.

        This path only needs factual text. Train and validation use the
        contrastive path to evaluate the auxiliary objective as well.
        """
        batch_text_embeddings = []
        for text in batch_text:
            batch_text_embeddings.append(self.bert_linear(self.text_embedding(text)).unsqueeze(0))
        batch_text_embeddings = torch.cat(batch_text_embeddings, dim=0)  # [batch_size, 768]

        batch_seq = batch_seq.float().to(self.device)
        batch_series_embeddings = self.moment_model(x_enc=batch_seq).embeddings  # [batch_size, 1024]
        batch_series_embeddings = self.embed_project(batch_series_embeddings)  # [batch_size, 768]
        batch_series_embeddings = batch_series_embeddings + self.residual_project(
            batch_seq.reshape(-1, self.seq_len * self.d))
        batch_input_embeddings = torch.stack((batch_text_embeddings, batch_series_embeddings),
                                             dim=1)  # [batch_size, 2, 768]

        # xAI modality ablations replace this fusion with a single embedding.
        batch_input_embeddings = self.fuse_project(
            batch_input_embeddings.reshape(batch_input_embeddings.shape[0], -1))

        batch_output = self.gpt_model.drop(batch_input_embeddings).unsqueeze(1).to(self.device)
        for layer in self.gpt_model.h:
            if isinstance(batch_output, tuple):
                batch_output = batch_output[0]
            batch_output = layer(batch_output)
        batch_output = self.gpt_model.ln_f(batch_output[0])  # Final output after processing by GPT

        output_data = []
        for output in batch_output:
            output_data.append(
                self.output_project(output.reshape(1, self.gpt_model.ln_f.normalized_shape[0])).reshape(1, self.d,
                                                                                                        self.pred_len))
        output = torch.cat(output_data, dim=0)

        return output, batch_output, batch_series_embeddings, batch_text_embeddings

    def save_model_combined(self, save_path="model_checkpoint.pth", **kwargs):
        """Save model weights and metadata with the tokenizer beside the checkpoint."""
        checkpoint = {
            'gpt_state_dict': self.gpt_model.state_dict(),
            'moment_state_dict': self.moment_model.state_dict(),
            'bert_state_dict': self.bert_model.state_dict(),
            'bert_linear_state_dict': self.bert_linear.state_dict(),
            'embed_project_state_dict': self.embed_project.state_dict(),
            'fuse_project_state_dict': self.fuse_project.state_dict(),
            'output_project_state_dict': self.output_project.state_dict(),
            'residual_project_state_dict': self.residual_project.state_dict(),
            'gpt_ln_f_state_dict': self.gpt_model.ln_f.state_dict(),
            'metadata': kwargs  # Save any additional metadata like hyperparameters
        }

        torch.save(checkpoint, save_path)
        print(f"Model saved successfully to {save_path}")

        tokenizer_save_dir = os.path.join(os.path.dirname(save_path), 'tokenizer')
        self.tokenizer.save_pretrained(tokenizer_save_dir)
        print(f"Tokenizer saved successfully to {tokenizer_save_dir}")

    def load_model_combined(self, save_path="model_checkpoint.pth", optimizer=None, **kwargs):
        """Restore the trained components and tokenizer on the current device."""
        checkpoint = torch.load(save_path, map_location="cpu", weights_only=True)

        self.gpt_model.load_state_dict(checkpoint['gpt_state_dict'])
        self.gpt_model.ln_f.load_state_dict(checkpoint['gpt_ln_f_state_dict'])
        self.moment_model.load_state_dict(checkpoint['moment_state_dict'])
        self.bert_model.load_state_dict(checkpoint['bert_state_dict'])
        self.bert_linear.load_state_dict(checkpoint['bert_linear_state_dict'])
        self.embed_project.load_state_dict(checkpoint['embed_project_state_dict'])
        self.fuse_project.load_state_dict(checkpoint['fuse_project_state_dict'])
        self.output_project.load_state_dict(checkpoint['output_project_state_dict'])
        self.residual_project.load_state_dict(checkpoint['residual_project_state_dict'])

        save_folder_path = Path(save_path).parent
        tokenizer_path = os.path.join(save_folder_path,"tokenizer")
        self.tokenizer = RobertaTokenizer.from_pretrained(tokenizer_path)

        print(f"Model loaded successfully from {save_path}")
        return self

def contrastive_loss_objective(
        batch_output, batch_factual_embeddings, batch_counterfactual_embeddings,
        batch_negative_type_report_embeddings, margin=1.0):
    """Triplet hinge loss with an explicit factual positive and per-report negatives."""
    anchor = F.normalize(batch_output.reshape(batch_output.shape[0], -1), dim=-1)
    factual = F.normalize(batch_factual_embeddings, dim=-1)
    same_type_counterfactuals = F.normalize(batch_counterfactual_embeddings, dim=-1)
    other_type_counterfactuals = F.normalize(batch_negative_type_report_embeddings, dim=-1)
    negatives = torch.cat(
        [same_type_counterfactuals, other_type_counterfactuals], dim=1
    )

    pos_dist = torch.linalg.vector_norm(anchor - factual, dim=-1)
    neg_dist = torch.linalg.vector_norm(anchor.unsqueeze(1) - negatives, dim=-1)
    return F.relu(pos_dist.unsqueeze(1) - neg_dist + margin).mean()

def train(model, train_loader, test_loader, vali_loader, num_epochs, output_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.train()

    for param in model.parameters():
        param.requires_grad = True

    for param in model.gpt_model.wte.parameters():
        param.requires_grad = False
    for param in model.gpt_model.wpe.parameters():
        param.requires_grad = False

    for layer in model.gpt_model.h:
        for param in layer.parameters():
            param.requires_grad = True
    for param in model.gpt_model.ln_f.parameters():
        param.requires_grad = True

    for param in model.bert_model.parameters():
        param.requires_grad = False

    for param in model.moment_model.parameters():
        param.requires_grad = False

    for param in model.bert_model.pooler.parameters():
        param.requires_grad = True

    criterion_mse = nn.MSELoss()
    criterion_mae = nn.L1Loss()

    optimizer = optim.Adam([
        {'params': model.gpt_model.h.parameters(), 'lr': 1e-5},
        {'params': model.gpt_model.ln_f.parameters(), 'lr': 1e-5},
        {'params': model.fuse_project.parameters(), 'lr': 5e-7},
        {'params': model.bert_linear.parameters(), 'lr': 5e-7},
        {'params': model.moment_model.parameters(), 'lr': 1e-6},
        {'params': model.bert_model.parameters(), 'lr': 5e-7},
        {'params': model.embed_project.parameters(), 'lr': 1e-5},
        {'params': model.output_project.parameters(), 'lr': 1e-5},
        {'params': model.residual_project.parameters(), 'lr': 1e-5},
    ])

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.8)

    log_file = ""

    best_loss = float('inf')
    for epoch in range(num_epochs):
        # Restore training mode after validation calls eval().
        model.train()
        loss = 0

        for batch_text, batch_sent_reports, batch_negative_type_reprots, batch_seq, batch_pred, batch_seq_scale, batch_pred_scale in train_loader:
            batch_sent_reports = list(map(list, zip(*batch_sent_reports)))
            batch_negative_type_reprots = list(map(list, zip(*batch_negative_type_reprots)))

            output, batch_fusion_embeddings, batch_series_embeddings, batch_text_embeddings, batch_sent_report_embeddings, batch_negative_type_report_embeddings = model.predict_batch_contrastive(
                batch_text, batch_sent_reports, batch_negative_type_reprots,
                batch_seq_scale)

            mse_loss = criterion_mse(batch_pred_scale.float().to(device), output.float())

            mae_loss = criterion_mae(batch_pred_scale.float().to(device), output.float())

            contrastive_loss = contrastive_loss_objective(
                batch_series_embeddings, batch_text_embeddings,
                batch_sent_report_embeddings, batch_negative_type_report_embeddings)
            combined_loss = mse_loss + mae_loss + contrastive_loss

            optimizer.zero_grad()
            combined_loss.backward(retain_graph=True)
            # Clip before Adam consumes the gradients.
            clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            loss += combined_loss.item()
            print(f'Step in Epoch: {epoch + 1}/{num_epochs}, loss: {combined_loss}')
            log_file += f'Step in Epoch: {epoch + 1}/{num_epochs}, loss: {combined_loss}\n'

        scheduler.step()

        print(f'Epoch: {epoch + 1}/{num_epochs}, loss: {loss / len(train_loader)}')
        log_file += f'Epoch: {epoch + 1}/{num_epochs}, loss: {loss / len(train_loader)}\n'

        vali_combine_loss, vali_mse_loss, vali_mae_loss, vali_contras_loss = test(model, vali_loader)
        test_combine_loss, test_mse_loss, test_mae_loss, test_contras_loss = test(model, test_loader)
        print(
            f'Vali Combined Loss: {vali_combine_loss}, Vali MSE Loss: {vali_mse_loss}, Vali MAE Loss: {vali_mae_loss}, Vali Contrastive Loss: {vali_contras_loss}\n'
            f'Test Combined loss: {test_combine_loss}, Test MSE Loss: {test_mse_loss}, Test MAE Loss: {test_mae_loss}, Test Contrastive Loss: {test_contras_loss}')
        log_file += (
            f'Vali Combined Loss: {vali_combine_loss}, Vali MSE Loss: {vali_mse_loss}, Vali MAE Loss: {vali_mae_loss}\n'
            f'Test Combined loss: {test_combine_loss}, Test MSE Loss: {test_mse_loss}, Test MAE Loss: {test_mae_loss}')

        if output_path is not None:
            model_output_path = output_path
            log_output_path = os.path.join(output_path, "log.txt")
        else:
            model_output_path = "./model_output"
            log_output_path = os.path.join("./model_output", "log.txt")

        save_directory = Path(model_output_path)
        save_directory.mkdir(parents=True, exist_ok=True)

        # Checkpoint selection uses validation MSE.
        lastest_loss = float(vali_mse_loss)

        if lastest_loss < best_loss:
            best_loss = lastest_loss
            save_path = os.path.join(model_output_path, "best_model.pth")
            model.save_model_combined(save_path=save_path)
            print(
                f'Saving Best Model @ iter{epoch + 1}: Vali Combined Loss: {vali_combine_loss}, Vali MSE Loss: {vali_mse_loss}, Vali MAE Loss: {vali_mae_loss}\n'
                f'Test Combined loss: {test_combine_loss}, Test MSE Loss: {test_mse_loss}, Test MAE Loss: {test_mae_loss}')
            log_file += (
                f'Saving Best Model @ iter{epoch + 1}: Vali Combined Loss: {vali_combine_loss}, Vali MSE Loss: {vali_mse_loss}, Vali MAE Loss: {vali_mae_loss}\n '
                f'Test Combined loss: {test_combine_loss}, Test MSE Loss: {test_mse_loss}, Test MAE Loss: {test_mae_loss}')
        save_path = os.path.join(model_output_path, "lastest_model.pth")
        model.save_model_combined(save_path=save_path)
        with open(log_output_path, 'w') as f:
            f.write(log_file)

def test(model, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    criterion_mse = nn.MSELoss()
    criterion_mae = nn.L1Loss()

    combined_loss_output = 0
    mse_loss_output = 0
    mae_loss_output = 0
    contrastive_loss_output = 0
    sample_count = 0

    with torch.no_grad():
        for batch_idx, (batch_text, batch_sent_reports, batch_negative_type_reprots, batch_seq, batch_pred, batch_seq_scale, batch_pred_scale) in enumerate(tqdm(test_loader, desc="Testing", ncols=100, dynamic_ncols=True)):
            batch_sent_reports = list(map(list, zip(*batch_sent_reports)))
            batch_negative_type_reprots = list(map(list, zip(*batch_negative_type_reprots)))

            output, batch_fusion_embeddings, batch_series_embeddings, batch_text_embeddings, batch_sent_report_embeddings, batch_negative_type_report_embeddings = model.predict_batch_contrastive(
                batch_text, batch_sent_reports, batch_negative_type_reprots, batch_seq_scale)

            mse_loss = criterion_mse(output, batch_pred_scale.to(device))
            mae_loss = criterion_mae(output, batch_pred_scale.to(device))

            contrastive_loss = contrastive_loss_objective(
                batch_series_embeddings, batch_text_embeddings,
                batch_sent_report_embeddings, batch_negative_type_report_embeddings)
            combined_loss = mse_loss + mae_loss + contrastive_loss

            # Weight the partial final batch by its sample count.
            batch_size = output.shape[0]
            sample_count += batch_size
            combined_loss_output += combined_loss.item() * batch_size
            mse_loss_output += mse_loss.item() * batch_size
            mae_loss_output += mae_loss.item() * batch_size
            contrastive_loss_output += contrastive_loss.item() * batch_size

        if sample_count == 0:
            raise ValueError("Cannot evaluate an empty data loader")
        avg_combined_loss = combined_loss_output / sample_count
        avg_mse_loss = mse_loss_output / sample_count
        avg_mae_loss = mae_loss_output / sample_count
        avg_contrastive_loss = contrastive_loss_output / sample_count

    return avg_combined_loss, avg_mse_loss, avg_mae_loss, avg_contrastive_loss
