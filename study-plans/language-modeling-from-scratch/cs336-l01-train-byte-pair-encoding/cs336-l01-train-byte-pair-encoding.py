def train_bpe(corpus, vocab_size):
    """
    Trains a Byte Pair Encoding (BPE) tokenizer.

    Args:
        corpus: List of strings used to train the tokenizer.
        vocab_size: Maximum number of tokens in the vocabulary.

    Returns:
        Dictionary containing learned vocabulary entries and ordered merges.
    """

    # Step 1: Initialize vocabulary with all 256 possible byte values.
    # Each token ID maps to its corresponding byte representation.
    #
    # Example:
    # vocab[97] = b'a'
    # vocab[98] = b'b'
    #
    # We start with 256 tokens because a byte can have values from 0-255.
    vocab = {token_id: bytes([token_id]) for token_id in range(256)}

    # Step 2: Convert each string in the corpus into a sequence of UTF-8 bytes.
    #
    # Example:
    # "aba" -> [97, 98, 97]
    #
    # Each sequence initially contains individual byte IDs.
    sequences = [list(text.encode("utf-8")) for text in corpus]

    # Stores the merges learned during training.
    # Each merge will have the format [left_token, right_token, new_token_id].
    merges = []

    # Step 3: Keep learning new tokens until we reach vocab_size.
    while len(vocab) < vocab_size:

        # Dictionary to count how frequently each adjacent pair appears.
        # Example: (97, 98) might appear 5 times.
        pair_counts = {}

        # Go through every sequence in the corpus.
        for sequence in sequences:

            # zip(sequence, sequence[1:]) creates adjacent pairs.
            #
            # Example:
            # sequence = [97, 98, 97, 98]
            # pairs = [(97, 98), (98, 97), (97, 98)]
            for left, right in zip(sequence, sequence[1:]):

                pair = (left, right)

                # Increase the count for this pair.
                # If the pair hasn't appeared before, initialize it to 0.
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

        # If there are no adjacent pairs left, stop training.
        if not pair_counts:
            break

        # Step 4: Find the most frequent adjacent pair.
        #
        # max() selects the pair with the highest frequency.
        #
        # If multiple pairs have the same frequency, use their
        # byte representations to break ties deterministically.
        left, right = max(
            pair_counts,
            key=lambda pair: (
                pair_counts[pair],
                vocab[pair[0]],
                vocab[pair[1]]
            ),
        )

        # Step 5: Create a new token ID.
        #
        # Since the vocabulary currently contains IDs 0 to len(vocab)-1,
        # len(vocab) is the next available ID.
        new_id = len(vocab)

        # Create the new token by concatenating the bytes of the
        # two tokens being merged.
        #
        # Example:
        # vocab[97] = b'a'
        # vocab[98] = b'b'
        # vocab[256] = b'ab'
        vocab[new_id] = vocab[left] + vocab[right]

        # Record the merge so that we can reproduce the same
        # tokenization later.
        merges.append([left, right, new_id])

        # Step 6: Apply the selected merge to every sequence.
        updated_sequences = []

        for sequence in sequences:

            # This will hold the sequence after applying the merge.
            updated = []

            # Pointer used to iterate through the sequence.
            index = 0

            while index < len(sequence):

                # Check whether the current token and the next token
                # match the pair we selected for merging.
                if (
                    index + 1 < len(sequence)
                    and sequence[index] == left
                    and sequence[index + 1] == right
                ):

                    # Replace the two tokens with the new merged token.
                    updated.append(new_id)

                    # Skip both original tokens because they were merged.
                    index += 2

                else:
                    # No matching pair: keep the current token unchanged.
                    updated.append(sequence[index])

                    # Move forward by one position.
                    index += 1

            # Save the updated sequence.
            updated_sequences.append(updated)

        # Replace the old sequences with the newly merged sequences.
        # The next iteration will count pairs using these updated tokens.
        sequences = updated_sequences

    # Step 7: Extract only the newly learned vocabulary entries.
    #
    # We exclude the original 256 byte tokens.
    #
    # Convert each token's bytes into a list of integers.
    learned_vocab = [
        [token_id, list(vocab[token_id])]
        for token_id in range(256, len(vocab))
    ]

    # Return the learned vocabulary and the ordered merge operations.
    return {
        "vocab": learned_vocab,
        "merges": merges
    }