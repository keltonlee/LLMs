import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
import os
import argparse
from tokenizer import SimpleTokenizer
from dataset import SpeechesClassificationDataset, LanguageModelingDataset
from transformer import Encoder, Decoder, get_pad_mask, get_subsequent_mask, SparseDecoder, DisentangledDecoder
from FeedForwardClassifier import FeedforwardClassifier

from utilities import Utilities


seed = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

""" Hyperparameters to use for training to roughly match 
the numbers mentioned in the assignment description """
batch_size = 16  # Number of independent sequences  we will process in parallel
block_size = 32  # Maximum context length for predictions
learning_rate = 1e-3  # Learning rate for the optimizer
n_embd = 64  # Embedding dimension
n_head = 2  # Number of attention heads
n_layer = 4  # Number of transformer layers


eval_interval = 100  # How often to evaluate train and test perplexity during training
max_iters = 500 # For language modeling, we can process all the batches for the entire dataset, but that takes a while, so we'll limit it to 500 iterations. For batch size of 16 and block size of  32, this is roughly, this is  500 * 16 * 32 = 256000 tokens, SOTA LMs are trained on trillions of tokens, so this is a very small dataset.
eval_iters = 200  # Number of iterations to evaluate perplexity on the test set


## classifier training hyperparameters. It is a simple 1 hidden layer feedforward network, with input 
## size of 64, hidden size of 50 and output size of 3.

n_input = 64  # Input size for the classifier, should match the embedding size of the transformer
n_hidden = 100  # Hidden size for the classifier
n_output = 3  # Output size for the classifier, we have 3 classes
epochs_CLS = 15 # epochs for classifier training

def load_texts(directory):
    """
    This function loads all texts from the specified directory, ignoring any files with "test" in their name. The text is used for "training" the tokenizer. Since our tokenizer is simple, we don't need to do any training, but we still need to ignore the test data. 
    """

    texts = []
    files = os.listdir(directory)
    for filename in files: 
        if "test" in filename:  ## don't "read test files"
            continue
        with open(os.path.join(directory, filename), 'r', encoding='utf-8') as file:
            texts.append(file.read())
    return texts

def collate_batch(batch):
    """ Collate a batch of data into a single tensor with padding."""
    data, labels = zip(*batch)  # Separate the data and labels
    # Pad sequences to the fixed length
    padded_sequences = pad_sequence(data, batch_first=True, padding_value=0)
    padded_sequences = padded_sequences[:, :block_size]  # Truncate if longer
    # Add padding if shorter
    padded_sequences = torch.nn.functional.pad(padded_sequences, (0, max(0, block_size - padded_sequences.shape[1])), "constant", 0)
    labels = torch.stack(labels)  
    return padded_sequences, labels

def compute_classifier_accuracy(classifier, data_loader):
    """ Compute the accuracy of the classifier on the data in data_loader."""
    classifier.eval()
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for X, Y in data_loader:
            X, Y = X.to(device), Y.to(device)
            outputs = classifier(X)
            _, predicted = torch.max(outputs.data, 1)
            total_correct += (predicted == Y).sum().item()
            total_samples += Y.size(0)
        accuracy = (100 * total_correct / total_samples)
        classifier.train()
        return accuracy


def compute_perplexity(decoderLMmodel, data_loader, eval_iters=100):
    """ Compute the perplexity of the decoderLMmodel on the data in data_loader.
    Make sure to use the cross entropy loss for the decoderLMmodel.
    """
    decoderLMmodel.eval()
    losses= []
    for X, Y in data_loader:
        X, Y = X.to(device), Y.to(device)
        # loss = decoderLMmodel(X, Y) # your model should be computing the cross entropy loss
        trg_pad_idx = 0
        trg_mask = get_new_subsequent_mask(X) & get_pad_mask(X, trg_pad_idx)
        dec_output, *_ = decoderLMmodel(X, src_mask=trg_mask, return_attns = True)  # (batch_size, seq_len, vocab_size)
        # dec_output, *_ = decoderLMmodel(X, 10, src_mask=trg_mask, return_attns=True, global_positions=[0, 1])
        # dec_output, *_ = decoderLMmodel(X, return_attns=True)

        logits = dec_output.view(-1, dec_output.size(-1))  # Shape: [16*32, 5755]
        targets = Y.view(-1)  # Shape: [16*32]
        
        loss = F.cross_entropy(logits, targets)
        losses.append(loss.item())
        if len(losses) >= eval_iters: break

    losses = torch.tensor(losses)
    mean_loss = losses.mean()
    perplexity = torch.exp(mean_loss).item()  # Calculate perplexity as exp(mean loss)

    decoderLMmodel.train()
    return perplexity


def compute_sparse_perplexity(decoderLMmodel, data_loader, window_size, global_positions, eval_iters=100):
    """ Compute the perplexity of the decoderLMmodel on the data in data_loader.
    Make sure to use the cross entropy loss for the decoderLMmodel.
    """
    decoderLMmodel.eval()
    losses= []
    for X, Y in data_loader:
        X, Y = X.to(device), Y.to(device)
        trg_pad_idx = 0
        trg_mask = get_new_subsequent_mask(X) & get_pad_mask(X, trg_pad_idx)
        dec_output, *_ = decoderLMmodel(X, window_size, src_mask=trg_mask, return_attns=True, global_positions=global_positions)

        logits = dec_output.view(-1, dec_output.size(-1))  # Shape: [16*32, 5755]
        targets = Y.view(-1)  # Shape: [16*32]
        
        loss = F.cross_entropy(logits, targets)
        losses.append(loss.item())
        if len(losses) >= eval_iters: break

    losses = torch.tensor(losses)
    mean_loss = losses.mean()
    perplexity = torch.exp(mean_loss).item()  # Calculate perplexity as exp(mean loss)

    decoderLMmodel.train()
    return perplexity

def compute_accuracy(logits, labels):
    preds = torch.argmax(logits, dim=1)  # (batch_size)
    correct = (preds == labels).sum().item()  
    total = labels.size(0) 
    accuracy = correct / total 
    return accuracy

def get_new_subsequent_mask(seq):
    """
    Generates a subsequent mask for a sequence. Prevents the decoder from attending to future tokens.
    """
    seq_len = seq.size(1)  # Get sequence length
    subsequent_mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.uint8), diagonal=1)
    subsequent_mask = (subsequent_mask == 0)
    return subsequent_mask.unsqueeze(0)

def main():
    parser = argparse.ArgumentParser(description='Run model training in three parts')
    parser.add_argument('--part', type=str, required=True, help='three parts')
    parser.add_argument('--type', type=str, required=False, help='third part of which')

    args = parser.parse_args()

    print("Loading data and creating tokenizer ...")
    texts = load_texts('speechesdataset')
    tokenizer = SimpleTokenizer(' '.join(texts)) # create a tokenizer from the data
    print("Vocabulary size is", tokenizer.vocab_size)
    print(tokenizer.encode("<sos>")[0])

    train_CLS_dataset = SpeechesClassificationDataset(tokenizer, "speechesdataset/train_CLS.tsv")
    train_CLS_loader = DataLoader(train_CLS_dataset, batch_size=batch_size,collate_fn=collate_batch,shuffle=True)

    test_CLS_dataset = SpeechesClassificationDataset(tokenizer, "speechesdataset/test_CLS.tsv")
    test_CLS_loader = DataLoader(test_CLS_dataset, batch_size=batch_size,collate_fn=collate_batch,shuffle=True)

    inputfile = "speechesdataset/train_LM.txt"
    with open(inputfile, 'r', encoding='utf-8') as f:
        lmtrainText = f.read()
    train_LM_dataset = LanguageModelingDataset(tokenizer, lmtrainText,  block_size)
    train_LM_loader = DataLoader(train_LM_dataset, batch_size=batch_size, collate_fn=collate_batch, shuffle=True)

    testfile_hbush = "speechesdataset/test_LM_hbush.txt"
    with open(testfile_hbush, 'r', encoding='utf-8') as f:
        lmtestText_hbush = f.read()
    test_LM_dataset_hbush = LanguageModelingDataset(tokenizer, lmtestText_hbush,  block_size)
    test_LM_loader_hbush = DataLoader(test_LM_dataset_hbush, batch_size=batch_size, collate_fn=collate_batch, shuffle=True)

    testfile_obama = "speechesdataset/test_LM_obama.txt"
    with open(testfile_obama, 'r', encoding='utf-8') as f:
        lmtestText_obama = f.read()
    test_LM_dataset_obama = LanguageModelingDataset(tokenizer, lmtestText_obama,  block_size)
    test_LM_loader_obama = DataLoader(test_LM_dataset_obama, batch_size=batch_size, collate_fn=collate_batch, shuffle=True)

    testfile_wbush = "speechesdataset/test_LM_wbush.txt"
    with open(testfile_wbush, 'r', encoding='utf-8') as f:
        lmtestText_wbush = f.read()
    test_LM_dataset_wbush = LanguageModelingDataset(tokenizer, lmtestText_wbush,  block_size)
    test_LM_loader_wbush = DataLoader(test_LM_dataset_wbush, batch_size=batch_size, collate_fn=collate_batch, shuffle=True)

    if args.part == "1":
        encoder = Encoder(
            n_src_vocab=tokenizer.vocab_size, 
            d_word_vec=n_embd, 
            n_layers=n_layer, 
            n_head=n_head, 
            d_k=n_embd // n_head, 
            d_v=n_embd // n_head, 
            d_model=n_embd, 
            d_inner=n_embd * 4, 
            pad_idx=0, 
            dropout=0.1, 
            n_position=200
        ).to(device)

        # sanity check
        # utl = Utilities(tokenizer, encoder)
        # sentence = "That's how progress happens -- in societies and in our own lives."
        # utl.sanity_check(sentence, block_size, get_pad_mask)

        # for the classification  task, you will train for a fixed number of epochs like this:
        classifier = FeedforwardClassifier(n_input, n_hidden, n_output).to(device)
        optimizer = torch.optim.Adam(list(encoder.parameters()) + list(classifier.parameters()), lr = learning_rate)

        # train classifier
        for epoch in range(epochs_CLS):
            encoder.train()
            classifier.train()
            total_loss, total_accuracy = 0.0, 0.0
            for xb, yb in train_CLS_loader:
                xb, yb = xb.to(device), yb.to(device)

                # get padding mask
                src_pad_idx = 0
                src_mask = get_pad_mask(xb, src_pad_idx)

                # CLS training code here
                enc_output, *_ = encoder(xb, src_mask=src_mask, return_attns = True)  # (batch_size, seq_len, d_model)

                sentence_embedding = enc_output.mean(dim=1)  # (batch_size, d_model)

                logits = classifier(sentence_embedding)  # (batch_size, num_classes)
                
                loss = F.cross_entropy(logits, yb)
                total_loss += loss.item()
                accuracy = compute_accuracy(logits, yb)
                total_accuracy += accuracy

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            avg_loss = total_loss / len(train_CLS_loader)
            avg_accuracy = total_accuracy / len(train_CLS_loader)
            print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}, Accuracy: {avg_accuracy:.4f}")

            # evaluate
            encoder.eval()
            classifier.eval()

            test_total_accuracy = 0.0
            test_total_samples = 0

            with torch.no_grad(): 
                for xb, yb in test_CLS_loader:
                    xb, yb = xb.to(device), yb.to(device)

                    # get evaluate padding mask
                    eval_mask = get_pad_mask(xb, src_pad_idx)

                    enc_output, *_ = encoder(xb, src_mask=eval_mask, return_attns=True)  # (batch_size, seq_len, d_model)
                    sentence_embedding = enc_output.mean(dim=1)  # (batch_size, d_model)
                    logits = classifier(sentence_embedding)  # (batch_size, num_classes)

                    accuracy = compute_accuracy(logits, yb)
                    test_total_accuracy += accuracy * xb.size(0)  
                    test_total_samples += xb.size(0)  

            test_avg_accuracy = test_total_accuracy / test_total_samples
            print(f"Test Accuracy after Epoch {epoch+1}: {test_avg_accuracy:.4f}")
    

    elif args.part == "2":
        decoder = Decoder(
            n_src_vocab=tokenizer.vocab_size, 
            d_word_vec=n_embd, 
            n_layers=n_layer, 
            n_head=n_head, 
            d_k=n_embd // n_head, 
            d_v=n_embd // n_head, 
            d_model=n_embd, 
            d_inner=n_hidden, 
            pad_idx=0, 
            dropout=0.1, 
            n_position=200,
            alibi=False,
        ).to(device)

        print(f'vocab size: {tokenizer.vocab_size}')

        # sanity check
        utl = Utilities(tokenizer, decoder)
        sentence = "That's how progress happens -- in societies and in our own lives. That's how progress happens -- in societies and in our own lives."
        utl.sanity_check(sentence, block_size, get_new_subsequent_mask)

        dec_optimizer = torch.optim.Adam(list(decoder.parameters()), lr = learning_rate)
        losses = []

        # for the language modeling task, you will iterate over the training data for a fixed number of iterations like this:
        for i, (xb, yb) in enumerate(train_LM_loader):
            if i >= max_iters:
                break
            xb, yb = xb.to(device), yb.to(device)
            # LM training code here
            trg_pad_idx = 0
            # get_pad_mask(xb, trg_pad_idx) 
            trg_mask = get_new_subsequent_mask(xb) & get_pad_mask(xb, trg_pad_idx)

            decoder.train()
            total_loss = 0.0
            num_tokens = 0

            # decoder training code here
            dec_output, *_ = decoder(xb, src_mask=trg_mask, return_attns=True)  # (batch_size, seq_len, vocab_size)

            logits = dec_output.view(-1, dec_output.size(-1))  # Shape: [16*32, 5755]
            targets = yb.view(-1)  # Shape: [16*32]
            
            loss = F.cross_entropy(logits, targets)
            losses.append(loss.item())
            total_loss += loss.item()
            num_tokens += targets.numel()

            dec_optimizer.zero_grad()
            loss.backward()
            dec_optimizer.step()
        
            if (i + 1) % eval_interval == 0:
                # evaluate
                hbush_perplexity = compute_perplexity(decoder, test_LM_loader_hbush)
                obama_perplexity = compute_perplexity(decoder, test_LM_loader_obama)
                wbush_perplexity = compute_perplexity(decoder, test_LM_loader_wbush)

                loss_tensor = torch.tensor(losses)
                mean_loss = loss_tensor.mean()
                perplexity = torch.exp(mean_loss).item()
                losses = []

                print(f"Iter {i + 1}: Train Loss: {mean_loss:.4f}, Train Perplexity: {perplexity:.4f}, Test Perplexity(Hbush): {hbush_perplexity:.4f}, Test Perplexity(Obama): {obama_perplexity:.4f}, Test Perplexity(Wbush): {wbush_perplexity:.4f}")

    

    elif args.part == "3" and args.type == "alibi":
        decoder = Decoder(
            n_src_vocab=tokenizer.vocab_size, 
            d_word_vec=n_embd, 
            n_layers=n_layer, 
            n_head=n_head, 
            d_k=n_embd // n_head, 
            d_v=n_embd // n_head, 
            d_model=n_embd, 
            d_inner=n_hidden, 
            pad_idx=0, 
            dropout=0.1, 
            n_position=200,
            alibi=True,
        ).to(device)

        # sanity check
        # utl = Utilities(tokenizer, decoder)
        # sentence = "That's how progress happens -- in societies and in our own lives. That's how progress happens -- in societies and in our own lives."
        # utl.sanity_check(sentence, block_size)

        dec_optimizer = torch.optim.Adam(list(decoder.parameters()), lr = learning_rate)
        losses = []

        # for the language modeling task, you will iterate over the training data for a fixed number of iterations like this:
        for i, (xb, yb) in enumerate(train_LM_loader):
            if i >= max_iters:
                break
            xb, yb = xb.to(device), yb.to(device)
            # LM training code here
            trg_pad_idx = 0
            # get_pad_mask(xb, trg_pad_idx) 
            trg_mask = get_new_subsequent_mask(xb) & get_pad_mask(xb, trg_pad_idx)

            decoder.train()
            total_loss = 0.0
            num_tokens = 0

            # decoder training code here
            dec_output, *_ = decoder(xb, src_mask=trg_mask, return_attns=True)  # (batch_size, seq_len, vocab_size)

            logits = dec_output.view(-1, dec_output.size(-1))  # Shape: [16*32, 5755]
            targets = yb.view(-1)  # Shape: [16*32]
            
            loss = F.cross_entropy(logits, targets)
            losses.append(loss.item())
            total_loss += loss.item()
            num_tokens += targets.numel()

            dec_optimizer.zero_grad()
            loss.backward()
            dec_optimizer.step()
        
            if (i + 1) % eval_interval == 0:
                # evaluate
                hbush_perplexity = compute_perplexity(decoder, test_LM_loader_hbush)
                obama_perplexity = compute_perplexity(decoder, test_LM_loader_obama)
                wbush_perplexity = compute_perplexity(decoder, test_LM_loader_wbush)

                loss_tensor = torch.tensor(losses)
                mean_loss = loss_tensor.mean()
                perplexity = torch.exp(mean_loss).item()
                losses = []

                print(f"Iter {i + 1}: Train Loss: {mean_loss:.4f}, Train Perplexity: {perplexity:.4f}, Test Perplexity(Hbush): {hbush_perplexity:.4f}, Test Perplexity(Obama): {obama_perplexity:.4f}, Test Perplexity(Wbush): {wbush_perplexity:.4f}")


    elif args.part == "3" and args.type == "sparse":
        decoder = SparseDecoder(
            n_src_vocab=tokenizer.vocab_size, 
            d_word_vec=n_embd, 
            n_layers=n_layer, 
            n_head=n_head, 
            d_k=n_embd // n_head, 
            d_v=n_embd // n_head, 
            d_model=n_embd, 
            d_inner=n_hidden, 
            pad_idx=0, 
            dropout=0.1, 
            n_position=200,
            alibi=False,
        ).to(device)

        # sanity check
        # utl = Utilities(tokenizer, decoder)
        # sentence = "That's how progress happens -- in societies and in our own lives. That's how progress happens -- in societies and in our own lives."
        # utl.sanity_check(sentence, block_size)

        dec_optimizer = torch.optim.Adam(list(decoder.parameters()), lr = learning_rate)
        losses = []
        window_size = 2
        global_positions = [0, 1]

        # for the language modeling task, you will iterate over the training data for a fixed number of iterations like this:
        for i, (xb, yb) in enumerate(train_LM_loader):
            if i >= max_iters:
                break
            xb, yb = xb.to(device), yb.to(device)
            # LM training code here
            trg_pad_idx = 0
            # get_pad_mask(xb, trg_pad_idx) 
            trg_mask = get_new_subsequent_mask(xb) & get_pad_mask(xb, trg_pad_idx)

            decoder.train()
            total_loss = 0.0
            num_tokens = 0

            # decoder training code here
            dec_output, *_ = decoder(xb, window_size, src_mask=trg_mask, return_attns=True, global_positions=global_positions)  # (batch_size, seq_len, vocab_size)

            logits = dec_output.view(-1, dec_output.size(-1))  # Shape: [16*32, 5755]
            targets = yb.view(-1)  # Shape: [16*32]
            
            loss = F.cross_entropy(logits, targets)
            losses.append(loss.item())
            total_loss += loss.item()
            num_tokens += targets.numel()

            dec_optimizer.zero_grad()
            loss.backward()
            dec_optimizer.step()
        
            if (i + 1) % eval_interval == 0:
                # evaluate
                hbush_perplexity = compute_sparse_perplexity(decoder, test_LM_loader_hbush, window_size, global_positions)
                obama_perplexity = compute_sparse_perplexity(decoder, test_LM_loader_obama, window_size, global_positions)
                wbush_perplexity = compute_sparse_perplexity(decoder, test_LM_loader_wbush, window_size, global_positions)

                loss_tensor = torch.tensor(losses)
                mean_loss = loss_tensor.mean()
                perplexity = torch.exp(mean_loss).item()
                losses = []

                print(f"Iter {i + 1}: Train Loss: {mean_loss:.4f}, Train Perplexity: {perplexity:.4f}, Test Perplexity(Hbush): {hbush_perplexity:.4f}, Test Perplexity(Obama): {obama_perplexity:.4f}, Test Perplexity(Wbush): {wbush_perplexity:.4f}")


    elif args.part == "3" and args.type == "disentangled":
        decoder = DisentangledDecoder(
            n_src_vocab=tokenizer.vocab_size, 
            d_word_vec=n_embd, 
            n_layers=n_layer, 
            n_head=n_head, 
            d_k=n_embd // n_head, 
            d_v=n_embd // n_head, 
            d_model=n_embd, 
            d_inner=n_hidden, 
            pad_idx=0, 
            max_relative_position=block_size//2,
            dropout=0.1, 
            n_position=200,
        ).to(device)

        dec_optimizer = torch.optim.Adam(list(decoder.parameters()), lr = learning_rate)
        losses = []

        # for the language modeling task, you will iterate over the training data for a fixed number of iterations like this:
        for i, (xb, yb) in enumerate(train_LM_loader):
            if i >= max_iters:
                break
            xb, yb = xb.to(device), yb.to(device)
            # LM training code here
            trg_pad_idx = 0
            # get_pad_mask(xb, trg_pad_idx) 
            trg_mask = get_new_subsequent_mask(xb) & get_pad_mask(xb, trg_pad_idx)

            decoder.train()
            total_loss = 0.0
            num_tokens = 0

            # decoder training code here
            dec_output, *_ = decoder(xb, src_mask=trg_mask, return_attns=True)  # (batch_size, seq_len, vocab_size)

            logits = dec_output.view(-1, dec_output.size(-1))  # Shape: [16*32, 5755]
            targets = yb.view(-1)  # Shape: [16*32]
            
            loss = F.cross_entropy(logits, targets)
            losses.append(loss.item())
            total_loss += loss.item()
            num_tokens += targets.numel()

            dec_optimizer.zero_grad()
            loss.backward()
            dec_optimizer.step()
        
            if (i + 1) % eval_interval == 0:
                # evaluate
                hbush_perplexity = compute_perplexity(decoder, test_LM_loader_hbush)
                obama_perplexity = compute_perplexity(decoder, test_LM_loader_obama)
                wbush_perplexity = compute_perplexity(decoder, test_LM_loader_wbush)

                loss_tensor = torch.tensor(losses)
                mean_loss = loss_tensor.mean()
                perplexity = torch.exp(mean_loss).item()
                losses = []

                print(f"Iter {i + 1}: Train Loss: {mean_loss:.4f}, Train Perplexity: {perplexity:.4f}, Test Perplexity(Hbush): {hbush_perplexity:.4f}, Test Perplexity(Obama): {obama_perplexity:.4f}, Test Perplexity(Wbush): {wbush_perplexity:.4f}")


if __name__ == "__main__":
    main()
