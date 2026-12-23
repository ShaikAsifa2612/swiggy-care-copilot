# Text classification report

## Cleaning examples

| original                                                                              | cleaned (clean_text)                                                              | preprocessed                                       |
|:--------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------|:---------------------------------------------------|
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint              |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT                   | got paneer instead of chicken wrong item delivered this is urgent                 | got paneer instead chicken wrong item deliv urgent |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT                     | card was charged and the app says payment pending this is urgent                  | card charg app say payment pend urgent             |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474       | incomplete order delivered the raita is absent                                    | incomplet order deliv raita absent                 |
| order delayed by almost an hour, nobody is updating me, thanks                        | order delayed by almost an hour nobody is updating me thanks                      | order delay hour updat thank                       |

Stop words are scikit-learn's English list, keeping "not", "no" and "never" because they change the meaning of a complaint.

## Stemming versus lemmatization

| word       | Porter stem (chosen)   | lemma (simplemma)   |
|:-----------|:-----------------------|:--------------------|
| delivery   | deliveri               | delivery            |
| received   | receiv                 | receive             |
| vegetables | veget                  | vegetable           |

Porter stemming is used. A care router only has to group word forms of the same complaint, not print readable words, and stemming does that quickly with no extra language data.

## Bag of Words and TF-IDF

| matrix       |   vocabulary size | shape     |   zero cells (%) |
|:-------------|------------------:|:----------|-----------------:|
| Bag of Words |               173 | 900 x 173 |            95.99 |
| TF-IDF       |               173 | 900 x 173 |            95.99 |

## tfidf_manual, step by step

Ticket T0545: "I was promised a refund but nothing has come back to my account, very disappointed!!!"

Terms after preprocessing (5): `promis refund come account disappoint`

1. tf("refund") = 1 / 5 = 0.200000
2. documents containing "refund" = 129 of 900
3. idf = ln(900 / 129) = 1.942582
4. tf x idf = 0.200000 x 1.942582 = 0.388516

Function output: **0.388516**

Five highest-scoring terms of this ticket:

| term       |    score |
|:-----------|---------:|
| come       | 0.716704 |
| promis     | 0.562682 |
| account    | 0.522548 |
| disappoint | 0.507943 |
| refund     | 0.388516 |

## Class balance

| category              |   tickets |
|:----------------------|----------:|
| refund_status         |       150 |
| wrong_or_missing_item |       150 |
| payment_failure       |       150 |
| late_delivery         |       150 |
| app_or_account        |       150 |
| food_quality          |       150 |

## Classifier 1: TF-IDF + logistic regression

| category              |   precision |   recall |     F1 |
|:----------------------|------------:|---------:|-------:|
| app_or_account        |      0.9333 |   0.9333 | 0.9333 |
| food_quality          |      1.0000 |   0.9667 | 0.9831 |
| late_delivery         |      0.9355 |   0.9667 | 0.9508 |
| payment_failure       |      0.9375 |   1.0000 | 0.9677 |
| refund_status         |      1.0000 |   0.9000 | 0.9474 |
| wrong_or_missing_item |      0.9355 |   0.9667 | 0.9508 |

Macro-F1: **0.9555**

| true \ predicted      |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               28 |              0 |               1 |                 1 |               0 |                       0 |
| food_quality          |                0 |             29 |               0 |                 0 |               0 |                       1 |
| late_delivery         |                1 |              0 |              29 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 1 |              27 |                       1 |
| wrong_or_missing_item |                0 |              0 |               1 |                 0 |               0 |                      29 |

## Classifier 2

Not run yet. Run `python -m src.text`.
