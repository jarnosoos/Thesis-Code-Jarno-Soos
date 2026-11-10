from pathlib import Path
import numpy as np
import pandas as pd
import re
from scipy.optimize import minimize, brentq
from scipy.special import expit, softmax, logsumexp
import ast
import matplotlib.pyplot as plt

calibration_results = Path.cwd() / "Calibration results"
calibration_results.mkdir(exist_ok=True)

def draw_age_and_gender(
    n_agents,
    year,
    age_gender_distribution,
    rng
):
    """
    Randomly draw an age and gender combination for each agent
    based on the population distribution for the selected year.

    Returns a list of (age, gender) tuples.
    """

    # Select the population distribution for the requested year
    distribution = age_gender_distribution[year]

    categories = []
    probabilities = []

    # Create a category and probability for each age × gender combination
    for age in distribution.index:
        for gender in distribution.columns:

            categories.append((age, gender))
            probabilities.append(
                distribution.loc[age, gender]
            )

    # Convert to a probability array and ensure it sums to 1
    probabilities = np.array(
        probabilities,
        dtype=float
    )
    probabilities /= probabilities.sum()

    # Draw age × gender combinations according to their probabilities
    sampled_categories = rng.choice(
        len(categories),
        size=n_agents,
        p=probabilities
    )

    return [
        categories[i]
        for i in sampled_categories
    ]


def draw_education(
    year,
    age,
    gender,
    education_distributions,
    rng
):
    """
    Randomly assign an education level based on year, age group,
    and gender, using the normalized education distributions.

    If 'Below primary' is absent from the data, its probability
    is set to zero.
    """

    # Map exact age to the age group used in the education data
    age_group = get_education_age_group(age)

    # Select the education distribution for the requested year
    distribution = education_distributions[year]

    # Define the desired education-level order
    education_levels = [
        "Below primary",
        "Primary",
        "Secondary",
        "High school",
        "Bachelor",
        "Master"
    ]

    # Get probabilities for the requested age group and gender
    probabilities = (
        distribution
        .reindex(education_levels)
        .loc[:, (age_group, gender)]
        .fillna(0)
        .to_numpy(dtype=float)
        .ravel()
    )

    # Draw an education level
    return rng.choice(
        education_levels,
        p=probabilities
    )

def get_education_age_group(age):
    """
    Map an agent's exact age to the age group used in the
    education distribution data. Ages 75 and older use the
    65-75 age group.
    """

    if age < 25:
        return "15-25"
    elif age < 35:
        return "25-35"
    elif age < 45:
        return "35-45"
    elif age < 55:
        return "45-55"
    elif age < 65:
        return "55-65"
    else:
        return "65-75"

def draw_income(year, age, gender, income_distributions, rng):
    """
    Draw an income using percentile and age-group categories
    inferred from the selected year's income distribution.
    """

    distribution = income_distributions[year]

    # Infer available age groups and genders from column levels
    available_age_groups = (
        distribution.columns.get_level_values(0).unique().tolist()
    )
    available_genders = (
        distribution.columns.get_level_values(1).unique().tolist()
    )

    age_group = get_income_age_group(age, available_age_groups)

    if gender not in available_genders:
        raise ValueError(f"Gender {gender!r} is not available")

    # Infer percentile probabilities from index labels
    percentile_labels = distribution.index.astype(str)
    probabilities = np.array([
        int(label.lower().removeprefix("p")) / 100
        for label in percentile_labels
    ])

    # Sort percentiles by probability
    order = np.argsort(probabilities)
    probabilities = probabilities[order]
    percentile_labels = percentile_labels[order]

    incomes = distribution.loc[
        percentile_labels, (age_group, gender)
    ].to_numpy(dtype=float)

    if len(probabilities) < 2 or np.any(np.diff(probabilities) <= 0):
        raise ValueError("At least two unique percentiles are required")

    # Draw percentile position
    u = rng.uniform(0, 1)

    if u < probabilities[0]:
        slope = (
            (incomes[1] - incomes[0])
            / (probabilities[1] - probabilities[0])
        )
        income = incomes[0] + slope * (u - probabilities[0])

    elif u <= probabilities[-1]:
        income = np.interp(u, probabilities, incomes)

    else:
        slope = (
            (incomes[-1] - incomes[-2])
            / (probabilities[-1] - probabilities[-2])
        )
        income = incomes[-1] + slope * (u - probabilities[-1])

    return round(max(0, income), 1)

def get_income_age_group(age, available_age_groups):
    """
    Infer the appropriate age group from the dataset's labels.

    Supports:
      - Consecutive age bands: 0-15, 15-25, 25-35
      - Integer age bands: 15-19, 20-24, 25-29
      - Open-ended bands: 60+, 85+
    """
    groups = []

    for group in available_age_groups:
        label = str(group)
        numbers = [int(n) for n in re.findall(r"\d+", label)]

        if "+" in label:
            groups.append((numbers[0], float("inf"), group, True))
        elif len(numbers) >= 2:
            lower, upper = numbers[:2]

            # Bands such as 15-19 include both endpoints.
            # Bands such as 15-25 are interpreted as [15, 25).
            inclusive_upper = upper - lower == 4

            groups.append((lower, upper, group, inclusive_upper))

    # Prefer the group with the highest lower boundary if
    # age bands share a boundary.
    matches = []

    for lower, upper, group, inclusive_upper in groups:
        if lower <= age and (
            age <= upper if inclusive_upper else age < upper
        ):
            matches.append((lower, group))

    if matches:
        return max(matches, key=lambda x: x[0])[1]

    raise ValueError(
        f"No age group found for age {age}. "
        f"Available groups: {available_age_groups}"
    )

def draw_environmental_awareness(
    year,
    gender,
    environmental_awareness,
    rng
):
    """
    Randomly assign an individual's environmental awareness score
    based on the yearly mean and individual variation.
    """

    # Select the environmental awareness mean for the requested year
    yearly_mean = environmental_awareness.loc[year, "environmental concern"]

    # Draw individual variation around the yearly mean
    awareness = rng.normal(
        loc=yearly_mean,
        scale=16.2
    )

    # Apply the gender difference reported in the study
    if gender == "men":
        awareness -= 0.066 * 16.2
    elif gender == "women":
        awareness += 0.066 * 16.2

    return round(awareness, 1)

def draw_charity_concern(
    year,
    charity_concern,
    rng
):
    """
    Randomly assign an individual's charity concern score
    based on the yearly latent mean.

    The latent mean is derived from the percentage of people
    active in charity behaviour. Individual charity concern is
    drawn from a normal distribution with a standard deviation
    of 1.
    """

    # Select the latent mean for the requested year
    yearly_mean = charity_concern.loc[
        year,
        "latent mean"
    ]

    # Draw individual charity concern
    concern = rng.normal(
        loc=yearly_mean,
        scale=1
    )

    return round(concern, 2)

def draw_fashion_awareness(
    year,
    age,
    gender,
    fashion_awareness,
    rng
):
    """
    Randomly assign an individual's fashion awareness value.

    Supports two input formats:
    1. Age- and gender-specific data with MultiIndex columns:
       (age_group, gender)
    2. Gender-specific data with columns:
       gender

    Individual heterogeneity is introduced using a lognormal
    distribution calibrated to the observed relative variation
    in clothing expenditure.
    """

    # Select the mean fashion awareness for the agent
    if isinstance(fashion_awareness.columns, pd.MultiIndex):
        # Data distinguishes between age groups and gender
        age_group = get_fashion_age_group(age)

        yearly_mean = fashion_awareness.loc[
            year,
            (age_group, gender)
        ]
    else:
        # Data distinguishes only between gender
        yearly_mean = fashion_awareness.loc[
            year,
            gender
        ]

    # Coefficient of variation based on clothing expenditure data
    cv = 5.7 / 4.2

    # Convert the coefficient of variation to lognormal parameters
    sigma_log = np.sqrt(np.log(1 + cv**2))

    mu_log = np.log(yearly_mean) - 0.5 * sigma_log**2

    # Draw individual fashion awareness
    awareness = rng.lognormal(
        mean=mu_log,
        sigma=sigma_log
    )

    return round(awareness, 2)

def get_fashion_age_group(age):

    """
    Helper function to map an agent's exact age to the age group
    used in the fashion awareness distribution data.
    """

    if age < 25:
        return "0-25"
    elif age < 35:
        return "25-35"
    elif age < 45:
        return "35-45"
    elif age < 55:
        return "45-55"
    elif age < 65:
        return "55-65"
    elif age < 75:
        return "65-75"
    else:
        return "75+"

def draw_repair_skill(
    year,
    age,
    gender,
    repair_skill_fractions,
    rng
):

    """
    Randomly assign whether an individual has hand-sewing repair skills.
    The fraction in the data represents the probability of having the skill.
    """

    if isinstance(repair_skill_fractions.columns, pd.MultiIndex):
        age_group = get_repair_age_group(age)
        probability = repair_skill_fractions.loc[
            year, (age_group, gender)
        ]
    elif year in repair_skill_fractions.index:
        probability = repair_skill_fractions.loc[year, gender]
    else:
        probability = repair_skill_fractions.loc[
            gender, "repair_skill_mean"
        ]

    return rng.binomial(n=1, p=probability)

def get_repair_age_group(age):
    """Return the repair-skill age group corresponding to an exact age."""

    if age < 25:
        return "15-24"
    elif age < 40:
        return "25-39"
    elif age < 55:
        return "40-54"
    else:
        return "55-70"


def draw_garment_purchases(
    age,
    gender,
    year,
    purchase_percentiles,
    relative_garment_purchases,
    rng
):
    
    # Use age- and gender-specific distribution if available;
    # otherwise, use the pooled purchase distribution.
    if isinstance(purchase_percentiles.index, pd.MultiIndex):
        if age < 25:
            age_group = "15-24"
        elif age < 40:
            age_group = "25-39"
        elif age < 55:
            age_group = "40-54"
        else:
            age_group = "55-70"

        distribution = purchase_percentiles.loc[
            age_group, gender
        ]
    else:
        # Pooled distribution, independent of age and gender
        if isinstance(purchase_percentiles, pd.Series):
            distribution = purchase_percentiles
        elif "purchased_items" in purchase_percentiles.columns:
            distribution = purchase_percentiles["purchased_items"]
        else:
            distribution = purchase_percentiles.iloc[:, 0]

    # Draw a random percentile and interpolate the number of pieces
    percentile = rng.uniform(0, 1)

    pieces = np.interp(
        percentile,
        distribution.index.to_numpy(dtype=float),
        distribution.to_numpy(dtype=float)
    )

    # Adjust for yearly differences in garment purchases
    relative_score = relative_garment_purchases.loc[
        year, "normalized quantity per person"
    ]

    adjusted_pieces = pieces * relative_score

    # Round only after applying the yearly adjustment
    return round(adjusted_pieces)

def draw_garment_type(
    gender,
    wardrobe_distribution,
    rng
):
    """
    Draw one garment type based on the agent's gender
    and the corresponding wardrobe distribution.
    """

    garment_types = wardrobe_distribution.index.to_numpy()

    probabilities = (
        wardrobe_distribution[gender].to_numpy()
    )

    garment_type = rng.choice(
        garment_types,
        p=probabilities
    )

    return garment_type


def draw_occasionality(garment_type, occasionality_by_garment_type, rng):
    """
    Randomly determine whether a garment is for casual (0) or occasional (1) wear.

    Each garment has a probability of being occasional wear based on the garment type.
    """
    
    occasional_prob = occasionality_by_garment_type.loc[
        garment_type, "occasional"
    ] / 100

    occasionality = rng.choice(
        [1, 0],
        p=[occasional_prob, 1-occasional_prob]
    )
    
    return occasionality

def draw_brand(rng):
    """
    Randomly determine whether a garment is a designer/luxury brand.

    Each garment has a 17% probability of being a designer/luxury brand
    and an 84% probability of not being one.
    """

    brand = rng.choice(
        [1, 0],
        p=[0.17, 0.83]
    )

    return brand

def draw_within_price(
    year,
    garment_type,
    brand,
    garment_price_distribution,
    garment_price_per_year,
    rng
):
    """
    Draw a relative within-garment price factor.
    Brand multipliers are normalized to a weighted average of 1.
    """

    row = garment_price_distribution.loc[garment_type]

    cv = row["price_cv"]

    cv_resid = cv * np.sqrt(1 - 0.15)
    sigma_log = np.sqrt(np.log1p(cv_resid**2))
    mu_log = -0.5 * sigma_log**2

    within_factor = rng.lognormal(
        mean=mu_log,
        sigma=sigma_log
    )

    if brand == 1:
        within_factor *= row["brand_multiplier"]
    else:
        within_factor *= row["non_brand_multiplier"]

    within_factor *= garment_price_per_year.loc[
        year, "relative_price_index"
    ]

    return within_factor


def draw_garment_quality(
    year,
    garment_type,
    gender,
    garment_quality_per_year,
    garment_quality_distribution,
    rng
):
    """
    Draw an individual garment quality value.

    The baseline quality is taken from the corresponding garment
    type, gender, and year. If gender-specific data are available,
    the corresponding gender is used. Otherwise, the "all" category
    is used.

    Individual heterogeneity is added using a zero-centred normal
    distribution, with the standard deviation determined by the
    garment type's coefficient of variation (CV).
    """

    gender_column = (garment_type, gender)
    all_column = (garment_type, "all")

    if gender_column in garment_quality_per_year.columns:

        baseline_quality = garment_quality_per_year.loc[
            year,
            gender_column
        ]

    elif all_column in garment_quality_per_year.columns:

        baseline_quality = garment_quality_per_year.loc[
            year,
            all_column
        ]

    else:

        raise KeyError(
            f"No quality data found for garment type "
            f"'{garment_type}' with gender '{gender}'. "
            f"Available columns for this garment type: "
            f"{[
                column
                for column in garment_quality_per_year.columns
                if column[0] == garment_type
            ]}"
        )

    cv = garment_quality_distribution.loc[garment_type,"cv_weight"]

    individual_deviation = rng.normal(
        loc=0,
        scale=cv
    )

    garment_quality = (
        baseline_quality
        + individual_deviation
    )

    return garment_quality

def draw_garment_fit(
    garment_type,
    gender,
    base_garment_fit_distribution,
    garment_fit_percentiles,
    rng
):
    
    # 1. Get baseline risk for garment type and gender
    gender_col = f"{gender}_base_risk"
    base_risk = base_garment_fit_distribution.loc[garment_type, gender_col]

    # 2. Draw a random percentile
    u = rng.uniform(0, 1)

    # 3. Get the gender-specific percentile distribution
    df = garment_fit_percentiles[
        garment_fit_percentiles["gender"] == gender
    ].sort_values("percentile")

    percentiles = np.r_[0, df["percentile"].to_numpy(), 1]
    values = np.r_[-1, df["value"].to_numpy(), 1]

    # 4. Interpolate to get heterogeneity
    heterogeneity = np.interp(u, percentiles, values)

    # 5. Combine baseline risk and heterogeneity
    return base_risk + heterogeneity

def create_agents_and_garments_for_both(
    creation_function,
    year,
    shared_parameters,
    country_parameters
):
    """
    Simulate and combine agents and garments for the Netherlands and India
    into two DataFrames for a given year.

    Runs the provided creation function separately for each country using
    shared and country-specific parameters. The resulting agent and garment
    DataFrames are then concatenated into a single DataFrame each.

    Country suffixes ("-nl" and "-in") are added to agent IDs, garment IDs,
    and garment owner IDs to ensure unique identifiers across countries and
    preserve the relationships between agents and their garments.
    """

    # --------------------------------------------------
    # 1. Run the simulations
    # --------------------------------------------------

    results = {}

    for country, parameters in country_parameters.items():

        results[country] = creation_function(
            year=year,
            **shared_parameters,
            **parameters
        )

    results_nl = results["nl"]
    results_in = results["in"]    

    agents_nl = results_nl[0].copy()
    garments_nl = results_nl[1].copy()

    agents_in = results_in[0].copy()
    garments_in = results_in[1].copy()

    # --------------------------------------------------
    # 2. Combine agents
    # --------------------------------------------------

    agents_nl["id"] = agents_nl["id"].astype(str) + "-nl"
    agents_in["id"] = agents_in["id"].astype(str) + "-in"

    agents = pd.concat(
        [agents_nl, agents_in],
        ignore_index=True
    )

    # --------------------------------------------------
    # 3. Combine garments
    # --------------------------------------------------

    garments_nl["id"] = garments_nl["id"].astype(str) + "-nl"
    garments_nl["owner_id"] = garments_nl["owner_id"].astype(str) + "-nl"

    garments_in["id"] = garments_in["id"].astype(str) + "-in"
    garments_in["owner_id"] = garments_in["owner_id"].astype(str) + "-in"

    garments = pd.concat(
        [garments_nl, garments_in],
        ignore_index=True
    )

    return agents, garments

def build_disposal_reason_model(
    creation_function,
    year,
    shared_parameters,
    country_parameters,
    targets,
    effects
):
    """
    Build and calibrate a disposal model combining garment data from the
    Netherlands and India. The model estimates disposal probabilities
    for quality, fit, and fashion based on garment characteristics
    and specified target shares.
    """

    # --------------------------------------------------
    # 1. Create and combine agents and garments
    # --------------------------------------------------

    agents, garments = create_agents_and_garments_for_both(
        creation_function=creation_function,
        year=year,
        shared_parameters=shared_parameters,
        country_parameters=country_parameters
    )

    # --------------------------------------------------
    # 2. Add owner fashion awareness to garments
    # --------------------------------------------------

    fashion_awareness = agents.set_index("id")["fashion_awareness"]

    garments["fashion_awareness"] = garments["owner_id"].map(
        fashion_awareness
    )

    # --------------------------------------------------
    # 3. Normalize disposal attributes
    # --------------------------------------------------

    attributes = [
        "fashion_awareness",
        "fit",
        "quality"
    ]

    garments, scaling_parameters = normalize_attributes(
        garments,
        attributes
    )

    # --------------------------------------------------
    # 4. Prepare calibration data
    # --------------------------------------------------

    targets = np.asarray(targets, dtype=float)
    targets = targets / targets.sum()

    effects = np.asarray(effects, dtype=float)

    if len(targets) != 3 or len(effects) != 3:
        raise ValueError("Provide three targets and three effects.")

    F = garments["fashion_awareness_z"].to_numpy()
    P = garments["fit_z"].to_numpy()
    Q = garments["quality_z"].to_numpy()

    # --------------------------------------------------
    # 5. Calibrate intercepts
    # --------------------------------------------------

    intercepts, optimization_loss = calibrate_intercepts(
        targets, effects, F, P, Q
    )

    # --------------------------------------------------
    # 6. Calculate final probabilities
    # --------------------------------------------------

    probabilities = predict_disposal_reason_probabilities(
        intercepts, effects, F, P, Q
    )

    garments["p_quality"] = probabilities[:, 0]
    garments["p_fit"] = probabilities[:, 1]
    garments["p_fashion"] = probabilities[:, 2]

    # --------------------------------------------------
    # 7. Save model parameters
    # --------------------------------------------------

    save_disposal_reason_model_parameters(
        year,
        targets,
        effects,
        intercepts,
        optimization_loss,
        scaling_parameters
    )

def normalize_attributes(garments, attributes, mask=None):
    """
    Normalize attributes using z-scores.

    Returns
    -------
    garments : pd.DataFrame
    scaling_parameters : dict
    """

    garments = garments.copy()

    if mask is None:
        mask = pd.Series(True, index=garments.index)

    scaling_parameters = {}

    for col in attributes:

        mean = garments.loc[mask, col].mean()
        std = garments.loc[mask, col].std()

        if std == 0 or pd.isna(std):
            raise ValueError(
                f"Cannot normalize {col}: standard deviation is zero or missing."
            )

        scaling_parameters[col] = {
            "mean": mean,
            "std": std
        }

        garments[col + "_z"] = (
            garments[col] - mean
        ) / std

    return garments, scaling_parameters

def predict_disposal_reason_probabilities(intercepts, effects, F, P, Q):
    """
    Calculate disposal probabilities for quality, fit, and fashion
    using a softmax function.
    """

    aQ, aP, aF = intercepts
    bQ, bP, bF = effects

    # Calculate scores for each disposal category.
    scores = np.column_stack([
        aQ - bQ * Q,
        aP + bP * P,
        aF + bF * F
    ])

    # Apply softmax to convert scores into probabilities.
    # Subtract the maximum score for numerical stability.
    exp_scores = np.exp(
        scores - scores.max(axis=1, keepdims=True)
    )

    return exp_scores / exp_scores.sum(axis=1, keepdims=True)

def calibrate_intercepts(targets, effects, F, P, Q):
    """
    Calibrate the intercepts so that the average predicted disposal
    probabilities match the specified target shares as closely as possible.
    """

    # Fix the quality intercept at zero, since only relative
    # differences between intercepts affect softmax probabilities.
    def objective(x):
        intercepts = np.array([0.0, x[0], x[1]])

        predicted = predict_disposal_reason_probabilities(
            intercepts, effects, F, P, Q
        )

        # Minimize the squared differences between predicted
        # average shares and the target shares.
        return np.sum(
            (predicted.mean(axis=0) - targets) ** 2
        )

    # Estimate the fit and fashion intercepts using BFGS optimization.
    result = minimize(
        objective,
        x0=[0.0, 0.0],
        method="BFGS",
        options={"gtol": 1e-10, "maxiter": 2000}
    )

    # Check whether optimization was successful.
    if not result.success and objective(result.x) > 1e-12:
        raise RuntimeError("Calibration failed: " + result.message)

    # Return all three intercepts, including the fixed quality intercept.
    intercepts = np.array([0.0, result.x[0], result.x[1]])

    return intercepts, objective(result.x)

def save_disposal_reason_model_parameters(
    year,
    targets,
    effects,
    intercepts,
    optimization_loss,
    scaling_parameters
):
    """
    Save disposal reason model parameters and normalization values
    to a CSV file.
    """
    
    model_parameters = {
        "year": year,
        "targets": targets.tolist(),
        "effects": effects.tolist(),
        "intercepts": intercepts.tolist(),
        "optimization_loss": optimization_loss
    }

    rows = [
        {"parameter": key, "value": str(value)}
        for key, value in model_parameters.items()
    ]

    # Add the means and standard deviations used for normalization.
    for col, values in scaling_parameters.items():
        rows.append({
            "parameter": col + "_mean",
            "value": values["mean"]
        })
        rows.append({
            "parameter": col + "_std",
            "value": values["std"]
        })

    pd.DataFrame(rows).to_csv(
        calibration_results / f"disposal_reason_model_{year}.csv",
        index=False
    )

def draw_disposal_reasons(results, model_file="disposal_reason_model_2022.csv", random_number=39):
    """
    Assign a disposal reason to each garment by sampling from probabilities
    calculated using the calibrated disposal model. The saved model parameters
    and 2022 normalization values are used to ensure consistency across years.
    """

    rng=np.random.default_rng(random_number)

    # 1. Load saved model parameters
    saved = pd.read_csv(calibration_results / model_file)
    parameters = dict(zip(saved["parameter"], saved["value"]))

    intercepts = np.array(ast.literal_eval(parameters["intercepts"]))
    effects = np.array(ast.literal_eval(parameters["effects"]))

    # 2. Retrieve agents and garments
    agents = results[0]
    garments = results[1].copy()

    # 3. Add fashion awareness from garment owners
    fashion_awareness = agents.set_index("id")["fashion_awareness"]

    garments["fashion_awareness"] = garments["owner_id"].map(
        fashion_awareness
    )

    # 4. Normalize using the saved 2022 means and SDs
    for col in ["fashion_awareness", "fit", "quality"]:
        mean = float(parameters[col + "_mean"])
        std = float(parameters[col + "_std"])

        garments[col + "_z"] = (garments[col] - mean) / std

    # 5. Calculate probabilities
    F = garments["fashion_awareness_z"].to_numpy()
    P = garments["fit_z"].to_numpy()
    Q = garments["quality_z"].to_numpy()

    aQ, aP, aF = intercepts
    bQ, bP, bF = effects

    scores = np.column_stack([
        aQ - bQ * Q,
        aP + bP * P,
        aF + bF * F
    ])

    exp_scores = np.exp(scores - scores.max(axis=1, keepdims=True))
    probabilities = exp_scores / exp_scores.sum(axis=1, keepdims=True)

    # 6. Randomly draw one reason per garment
    reasons = ["quality", "fit", "fashion"]

    garments["disposal_reason"] = [
        rng.choice(reasons, p=p)
        for p in probabilities
    ]

    return agents, garments

def build_repair_model(
    creation_function,
    year,
    shared_parameters,
    country_parameters,
    id_suffix,
    target_repair_rate
):
    """
    Build and calibrate a repair model.

    Creates agents and garments, normalizes repair-related
    attributes, calibrates repair probabilities, and samples
    repair outcomes.
    """

    # --------------------------------------------------
    # 1. Create agents and garments
    # --------------------------------------------------

    agents, garments = create_agents_and_garments_for_both(
        creation_function=creation_function,
        year=year,
        shared_parameters=shared_parameters,
        country_parameters=country_parameters
    )

    # --------------------------------------------------
    # 2. Add owner repair skills to garments
    # --------------------------------------------------

    repair_skills = agents.set_index("id")["repair_skills"]

    garments["repair_skills"] = garments["owner_id"].map(
        repair_skills
    )

    # --------------------------------------------------
    # 3. Normalize repair attributes
    # --------------------------------------------------

    attributes = ["repair_skills", "quality", "fit"]

    garments, scaling_parameters = normalize_attributes(
        garments,
        attributes
    )

    # --------------------------------------------------
    # 4. Identify calibration population
    # --------------------------------------------------

    mask = garments["id"].astype(str).str.endswith(id_suffix)

    if mask.sum() < 2:
        raise ValueError(
            "Insufficient observations in calibration population."
        )

    # --------------------------------------------------
    # 5. Calibrate repair model
    # --------------------------------------------------

    calibrated_beta, alpha, calibration = calibrate_repair_model(
        garments.loc[mask],
        target_repair_rate
    )

    # --------------------------------------------------
    # 6. Save model parameters
    # --------------------------------------------------

    save_repair_model_parameters(
        year=year,
        id_suffix=id_suffix,
        target_repair_rate=target_repair_rate,
        calibrated_beta=calibrated_beta,
        alpha=alpha,
        calibration=calibration,
        scaling_parameters=scaling_parameters
    )

def predict_repair_probabilities(
    alpha,
    beta,
    repair_skills,
    quality,
    fit,
    garment_types
):
    """
    Calculate repair probabilities using a logistic function.

    Underwear briefs/boxers and socks cannot be repaired.
    Their repair probabilities are therefore set to zero.
    """

    X = np.column_stack([
        repair_skills,
        quality,
        fit
    ])

    probabilities = expit(alpha + X @ beta)

    # Exclude underwear briefs/boxers and socks
    ineligible = (
        garment_types == "Underwear briefs/boxers and socks"
    )

    probabilities[ineligible] = 0.0

    return probabilities

def calculate_repair_correlations(X, probabilities):
    """
    Calculate expected Pearson correlations between
    attributes and the binary repair outcome.

    Uses the expected variance of a Bernoulli variable.
    """

    mean_y = probabilities.mean()

    std_y = np.sqrt(
        mean_y * (1 - mean_y)
    )

    correlations = []

    for j in range(X.shape[1]):

        x = X[:, j]

        covariance = np.mean(
            (x - x.mean()) * (probabilities - mean_y)
        )

        correlation = covariance / (
            x.std(ddof=0) * std_y
        )

        correlations.append(correlation)

    return np.array(correlations)

def calibrate_repair_model(garments, target_repair_rate):
    """
    Calibrate repair model coefficients and intercept.

    The target repair rate applies to the entire population.
    Underwear briefs/boxers and socks are included in the
    population but have a repair probability of zero.
    """

    attributes = [
        "repair_skills_z",
        "quality_z",
        "fit_z"
    ]

    target_correlations = {
        "repair_skills_z": 0.27,
        "quality_z": 0.51,
        "fit_z": -0.03
    }

    targets = np.array([
        target_correlations[col]
        for col in attributes
    ])

    X = garments[attributes].to_numpy(dtype=float)

    garment_types = garments["garment_type"].to_numpy()

    if not 0 < target_repair_rate < 1:
        raise ValueError(
            "Target repair rate must be between 0 and 1."
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "Missing or non-finite attribute values."
        )

    if np.any(X.std(axis=0) == 0):
        raise ValueError(
            "At least one attribute has zero variance."
        )

    # --------------------------------------------------
    # 1. Calculate probabilities and calibrate intercept
    # --------------------------------------------------

    def calculate_probabilities(beta):

        linear_effect = X @ beta

        ineligible = (
            garment_types == "Underwear briefs/boxers and socks"
        )

        # Calculate intercept using the entire population.
        # Ineligible garments always contribute zero.
        def intercept_objective(alpha):

            probabilities = expit(alpha + linear_effect)

            probabilities[ineligible] = 0.0

            return probabilities.mean() - target_repair_rate

        alpha = brentq(intercept_objective, -30, 30)

        probabilities = expit(alpha + linear_effect)

        probabilities[ineligible] = 0.0

        return alpha, probabilities

    # --------------------------------------------------
    # 2. Optimize coefficients
    # --------------------------------------------------

    def objective_function(beta):

        _, probabilities = calculate_probabilities(beta)

        achieved = calculate_repair_correlations(
            X,
            probabilities
        )

        return np.sum((achieved - targets) ** 2)

    result = minimize(
        objective_function,
        x0=np.full(len(attributes), 0.1),
        method="L-BFGS-B",
        bounds=[(0, 20)] * len(attributes)
    )

    if not result.success:
        raise RuntimeError(
            f"Repair model optimization failed: {result.message}"
        )

    # --------------------------------------------------
    # 3. Calculate final calibrated parameters
    # --------------------------------------------------

    beta = result.x

    alpha, probabilities = calculate_probabilities(beta)

    achieved = calculate_repair_correlations(
        X,
        probabilities
    )

    diagnostics = pd.DataFrame({
        "target_correlation": targets,
        "achieved_correlation": achieved,
        "difference": achieved - targets
    }, index=attributes)

    calibration = {
        "target_repair_rate": target_repair_rate,
        "expected_repair_rate": probabilities.mean(),
        "diagnostics": diagnostics,
        "optimizer_success": result.success,
        "objective_value": result.fun,
        "population_size": len(garments),
        "ineligible_garments": int(
            (garment_types == "Underwear briefs/boxers and socks").sum()
        )
    }

    return beta, alpha, calibration

def save_repair_model_parameters(
    year,
    id_suffix,
    target_repair_rate,
    calibrated_beta,
    alpha,
    calibration,
    scaling_parameters
):
    """
    Save repair model parameters and normalization values
    to a CSV file.
    """

    model_parameters = {
        "year": year,
        "target_repair_rate": target_repair_rate,
        "intercept": alpha,
        "coefficients": calibrated_beta.tolist(),
        "expected_repair_rate": calibration["expected_repair_rate"],
        "optimization_loss": calibration["objective_value"],
        "population_size": calibration["population_size"]
    }

    rows = [
        {"parameter": key, "value": str(value)}
        for key, value in model_parameters.items()
    ]

    # Add normalization parameters.
    for col, values in scaling_parameters.items():

        rows.append({
            "parameter": col + "_mean",
            "value": values["mean"]
        })

        rows.append({
            "parameter": col + "_std",
            "value": values["std"]
        })

    # Add correlation diagnostics.
    for attribute, row in calibration["diagnostics"].iterrows():

        rows.append({
            "parameter": attribute + "_target_correlation",
            "value": row["target_correlation"]
        })

        rows.append({
            "parameter": attribute + "_achieved_correlation",
            "value": row["achieved_correlation"]
        })

    pd.DataFrame(rows).to_csv(
        calibration_results / f"repair_model_{year}{id_suffix}.csv",
        index=False
    )

def draw_repair(
    results,
    model_file,
    random_number=39
):
    """
    Assign a repair outcome to each garment by sampling from probabilities
    calculated using the calibrated repair model.

    The saved model parameters and normalization values are used to ensure
    consistency across years.
    """

    rng=np.random.default_rng(random_number)

    # --------------------------------------------------
    # 1. Load saved model parameters
    # --------------------------------------------------

    saved = pd.read_csv(calibration_results / model_file)

    parameters = dict(zip(saved["parameter"], saved["value"]))

    intercept = float(parameters["intercept"])

    coefficients = np.array(
        ast.literal_eval(parameters["coefficients"])
    )

    # --------------------------------------------------
    # 2. Retrieve agents and garments
    # --------------------------------------------------

    agents = results[0]
    garments = results[1].copy()

    # --------------------------------------------------
    # 3. Add repair skills from garment owners
    # --------------------------------------------------

    repair_skills = agents.set_index("id")["repair_skills"]

    garments["repair_skills"] = garments["owner_id"].map(
        repair_skills
    )

    # --------------------------------------------------
    # 4. Normalize using saved calibration means and SDs
    # --------------------------------------------------

    for col in ["repair_skills", "quality", "fit"]:

        mean = float(parameters[col + "_mean"])
        std = float(parameters[col + "_std"])

        garments[col + "_z"] = (
            garments[col] - mean
        ) / std

    # --------------------------------------------------
    # 5. Calculate repair probabilities
    # --------------------------------------------------

    probabilities = predict_repair_probabilities(
        intercept,
        coefficients,
        garments["repair_skills_z"].to_numpy(),
        garments["quality_z"].to_numpy(),
        garments["fit_z"].to_numpy(),
        garments["garment_type"].to_numpy()
    )

    garments["repair_probability"] = probabilities

    # --------------------------------------------------
    # 6. Randomly draw repair outcomes
    # --------------------------------------------------

    garments["repair"] = rng.binomial(
        1,
        probabilities
    )

    return agents, garments

def build_sustainable_disposal_pathway_model(
    creation_function,
    year,
    shared_parameters,
    country_parameters,
    id_suffix,
    target_sustainable_disposal_rate,
    target_pathway_rates,
    convenience_data
):
    """
    Build and calibrate the complete disposal model.

    Stage 1:
        Calibrate sustainable disposal probabilities.

    Stage 2:
        Calibrate sustainable disposal pathway probabilities.

    Both stages use the same independent reference population.
    Actual sustainable disposal outcomes are not used for
    pathway calibration.

    All calibrated parameters are saved in one CSV file.
    """

    # --------------------------------------------------
    # 1. Create agents and garments
    # --------------------------------------------------

    agents, garments = create_agents_and_garments_for_both(
        creation_function=creation_function,
        year=year,
        shared_parameters=shared_parameters,
        country_parameters=country_parameters
    )

    # --------------------------------------------------
    # 2. Add owner attributes to garments
    # --------------------------------------------------

    education_mapping = {
        "Below primary": 0,
        "Primary": 1,
        "Secondary": 2,
        "High school": 3,
        "Bachelor": 4,
        "Master": 5
    }

    # Map education to an ordinal numerical scale
    agents["education"] = agents["education_level"].map(education_mapping)

    # Calculate garment price from within-type and between-type pricing
    garments["price"] = (
        garments["within_type_price"] * garments["between_type_price"]
    )

    owner_attributes = [
        "fashion_awareness",
        "environmental_awareness",
        "charity_concern"
    ]

    if id_suffix == "-in":
        owner_attributes += ["income", "education"]

    for attribute in owner_attributes:
        owner_values = agents.set_index("id")[attribute]

        garments[attribute] = garments["owner_id"].map(
            owner_values
        )

    # --------------------------------------------------
    # 3. Identify reference calibration population
    # --------------------------------------------------

    mask = garments["id"].astype(str).str.endswith(id_suffix)

    if mask.sum() < 2:
        raise ValueError(
            "Insufficient observations in calibration population."
        )

    calibration_garments = garments.loc[mask].copy()

    # --------------------------------------------------
    # 4. Normalize sustainable disposal attributes
    # --------------------------------------------------

    sustainable_attributes = [
        "fashion_awareness",
        "environmental_awareness",
        "quality",
        "price"
    ]

    if id_suffix == "-in":
        sustainable_attributes += ["income", "education"]

    # Normalize using the relevant calibration population only
    calibration_mask = garments["id"].astype(str).str.endswith(id_suffix)

    garments_normalized, sustainable_scaling_parameters = normalize_attributes(
        garments,
        sustainable_attributes,
        mask=calibration_mask
    )

    # --------------------------------------------------
    # 5. Calculate price thresholds
    # --------------------------------------------------

    price_q25 = calibration_garments["price"].quantile(0.25)
    price_q75 = calibration_garments["price"].quantile(0.75)

    if price_q25 >= price_q75:
        raise ValueError(
            "Price interquartile range must be greater than zero."
        )

    # --------------------------------------------------
    # 6. Calibrate discard model
    # --------------------------------------------------

    target_discard_rate = 1 - target_sustainable_disposal_rate

    calibrated_beta, alpha, sustainable_calibration = calibrate_sustainable_disposal_model(
        garments=garments_normalized.loc[mask],
        target_discard_rate=target_discard_rate,
        id_suffix=id_suffix,
        price_q25=price_q25,
        price_q75=price_q75
    )

    # --------------------------------------------------
    # 7. Store reference recovery rate
    # --------------------------------------------------

    reference_recovery_rate = float(
            convenience_data.loc[year, "recovery rate"]
        )

    # --------------------------------------------------
    # 8. Normalize sustainable disposal pathway attributes
    # --------------------------------------------------

    pathway_attributes = [
        "fashion_awareness",
        "charity_concern"
    ]

    pathway_garments, pathway_scaling_parameters = (
        normalize_attributes(
            calibration_garments.copy(),
            pathway_attributes
        )
    )

    # --------------------------------------------------
    # 9. Calibrate disposal pathway model
    # --------------------------------------------------

    calibrated_pathway_coefficients, pathway_intercepts, pathway_calibration = (
        calibrate_disposal_pathway_model(
            garments=pathway_garments,
            target_pathway_rates=target_pathway_rates
        )
    )

    # --------------------------------------------------
    # 10. Save both models in one CSV
    # --------------------------------------------------

    save_sustainable_disposal_model_parameters(
        year=year,
        id_suffix=id_suffix,

        # Sustainable disposal model
        target_discard_rate=target_discard_rate,
        calibrated_beta=calibrated_beta,
        alpha=alpha,
        sustainable_calibration=sustainable_calibration,
        sustainable_scaling_parameters=sustainable_scaling_parameters,
        price_q25=price_q25,
        price_q75=price_q75,
        reference_recovery_rate=reference_recovery_rate,

        # Disposal pathway model
        target_pathway_rates=target_pathway_rates,
        calibrated_pathway_coefficients=calibrated_pathway_coefficients,
        pathway_intercepts=pathway_intercepts,
        pathway_calibration=pathway_calibration,
        pathway_scaling_parameters=pathway_scaling_parameters
    )

def predict_discard_probabilities(
    alpha,
    beta,
    garments,
    id_suffix,
    price_q25,
    price_q75,
    convenience_change
):
    """
    Calculate discard probabilities using a logistic model.

    Low-priced garments have 1.36 times the discard odds
    of high-priced garments.

    Underwear/socks have 3.34 times the discard odds
    of other garment types.

    The convenience adjustment is applied proportionally
    after calculating the base discard probabilities.
    """

    attributes = [
        "fashion_awareness_z",
        "environmental_awareness_z",
        "quality_z"
    ]

    if id_suffix == "-in":
        attributes += ["income_z", "education_z"]

    X = garments[attributes].to_numpy(dtype=float)

    # --------------------------------------------------
    # 1. Continuous attribute effects
    # --------------------------------------------------

    linear_predictor = alpha + X @ beta

    # --------------------------------------------------
    # 2. Price effect
    # --------------------------------------------------

    price_score = (
        (garments["price"].to_numpy() - price_q25)
        / (price_q75 - price_q25)
    )

    price_score = np.clip(price_score, 0, 1)

    # Bottom 25%: +log(1.36)
    # Top 25%: baseline (0)
    # Between: linear interpolation
    price_effect = np.log(1.36) * (1 - price_score)

    linear_predictor += price_effect

    # --------------------------------------------------
    # 3. Underwear / socks effect
    # --------------------------------------------------

    underwear = (
        garments["garment_type"].to_numpy()
        == "Underwear briefs/boxers and socks"
    )

    linear_predictor += underwear * np.log(3.34)

    # --------------------------------------------------
    # 4. Calculate base discard probabilities
    # --------------------------------------------------

    probabilities = expit(linear_predictor)

    # --------------------------------------------------
    # 5. Apply proportional convenience adjustment
    # --------------------------------------------------

    convenience_adjustment = 0.371 * convenience_change

    probabilities *= (1 - convenience_adjustment)

    # Keep probabilities within the valid interval
    probabilities = np.clip(probabilities, 0, 1)

    return probabilities

def calculate_sustainable_disposal_correlations(X, probabilities):
    """
    Calculate expected Pearson correlations between
    continuous attributes and the binary discard outcome.
    """

    mean_y = probabilities.mean()

    std_y = np.sqrt(mean_y * (1 - mean_y))

    correlations = []

    for j in range(X.shape[1]):

        x = X[:, j]

        covariance = np.mean(
            (x - x.mean()) * (probabilities - mean_y)
        )

        correlation = covariance / (
            x.std(ddof=0) * std_y
        )

        correlations.append(correlation)

    return np.array(correlations)

def calibrate_sustainable_disposal_model(
    garments,
    target_discard_rate,
    id_suffix,
    price_q25,
    price_q75
):
    """
    Calibrate discard model coefficients and intercept.

    The target discard rate applies to the entire calibration
    population.

    Price and underwear effects are fixed odds multipliers.
    """

    # --------------------------------------------------
    # 1. Define attributes and target correlations
    # --------------------------------------------------

    attributes = [
        "fashion_awareness_z",
        "environmental_awareness_z",
        "quality_z"
    ]

    target_correlations = {
        "fashion_awareness_z": -0.13,
        "environmental_awareness_z": -0.10,
        "quality_z": -0.13
    }

    if id_suffix == "-in":
        attributes += ["income_z", "education_z"]

        target_correlations.update({
            "income_z": -0.10,
            "education_z": -0.20
        })

    targets = np.array([
        target_correlations[col]
        for col in attributes
    ])

    X = garments[attributes].to_numpy(dtype=float)

    if not 0 < target_discard_rate < 1:
        raise ValueError(
            "Target discard rate must be between 0 and 1."
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "Missing or non-finite attribute values."
        )

    if np.any(X.std(axis=0) == 0):
        raise ValueError(
            "At least one attribute has zero variance."
        )

    # --------------------------------------------------
    # 2. Calculate fixed price and garment-type effects
    # --------------------------------------------------

    price_score = (
        (garments["price"].to_numpy() - price_q25)
        / (price_q75 - price_q25)
    )

    price_score = np.clip(price_score, 0, 1)

    price_effect = np.log(1.36) * (1 - price_score)

    underwear = (
        garments["garment_type"].to_numpy()
        == "Underwear briefs/boxers and socks"
    )

    underwear_effect = underwear * np.log(3.34)

    fixed_effects = price_effect + underwear_effect

    # --------------------------------------------------
    # 3. Calculate probabilities and calibrate intercept
    # --------------------------------------------------

    def calculate_probabilities(beta):

        linear_effect = X @ beta + fixed_effects

        def intercept_objective(alpha):

            probabilities = expit(alpha + linear_effect)

            return probabilities.mean() - target_discard_rate

        alpha = brentq(
            intercept_objective,
            -40,
            40
        )

        probabilities = expit(alpha + linear_effect)

        return alpha, probabilities

    # --------------------------------------------------
    # 4. Optimize coefficients
    # --------------------------------------------------

    def objective_function(beta):

        _, probabilities = calculate_probabilities(beta)

        achieved = calculate_sustainable_disposal_correlations(
            X,
            probabilities
        )

        return np.sum((achieved - targets) ** 2)

    result = minimize(
        objective_function,
        x0=np.full(len(attributes), -0.1),
        method="L-BFGS-B",
        bounds=[(-20, 0)] * len(attributes)
    )

    if not result.success:
        raise RuntimeError(
            f"Disposal model optimization failed: {result.message}"
        )

    # --------------------------------------------------
    # 5. Calculate final calibrated parameters
    # --------------------------------------------------

    beta = result.x

    alpha, probabilities = calculate_probabilities(beta)

    achieved = calculate_sustainable_disposal_correlations(
        X,
        probabilities
    )

    diagnostics = pd.DataFrame({
        "target_correlation": targets,
        "achieved_correlation": achieved,
        "difference": achieved - targets
    }, index=attributes)

    calibration = {
        "target_discard_rate": target_discard_rate,
        "expected_discard_rate": probabilities.mean(),
        "diagnostics": diagnostics,
        "optimizer_success": result.success,
        "objective_value": result.fun,
        "population_size": len(garments),
        "underwear_garments": int(underwear.sum()),
        "price_q25": price_q25,
        "price_q75": price_q75,
        "underwear_odds_multiplier": 3.34,
        "low_vs_high_price_odds_multiplier": 1.36
    }

    return beta, alpha, calibration

def predict_disposal_pathway_probabilities(
    coefficients,
    intercepts,
    garments
):
    """
    Calculate probabilities for the four sustainable
    disposal pathways using a multinomial logistic model.
    """

    attributes = [
        "fashion_awareness_z",
        "charity_concern_z"
    ]

    X = garments[attributes].to_numpy(dtype=float)

    coefficients = np.asarray(coefficients, dtype=float)
    intercepts = np.asarray(intercepts, dtype=float)

    if not np.isfinite(X).all():
        raise ValueError(
            "Missing or non-finite attribute values."
        )

    linear_predictor = intercepts + X @ coefficients.T

    # Softmax transformation.
    linear_predictor -= linear_predictor.max(
        axis=1,
        keepdims=True
    )

    exp_predictor = np.exp(linear_predictor)

    probabilities = (
        exp_predictor
        / exp_predictor.sum(axis=1, keepdims=True)
    )

    return probabilities

def calculate_disposal_pathway_correlations(
    X,
    probabilities
):
    """
    Calculate expected Pearson correlations between
    continuous attributes and the individual pathway outcomes.
    """

    correlations = np.zeros(
        (X.shape[1], probabilities.shape[1])
    )

    for j in range(X.shape[1]):

        x = X[:, j]

        for k in range(probabilities.shape[1]):

            p = probabilities[:, k]

            mean_y = p.mean()
            std_y = np.sqrt(mean_y * (1 - mean_y))

            covariance = np.mean(
                (x - x.mean()) * (p - mean_y)
            )

            correlations[j, k] = (
                covariance / (x.std(ddof=0) * std_y)
            )

    return correlations

def calibrate_disposal_pathway_model(
    garments,
    target_pathway_rates
):
    """
    Calibrate a multinomial disposal pathway model.

    Target correlations:
        fashion awareness -> donation to friends/family: 0.12
        charity concern -> donation to charity: 0.36

    All other predictor effects are fixed at zero.
    """

    pathway_names = [
        "recycling",
        "donation_to_charity",
        "donation_to_friends_or_family",
        "selling"
    ]

    attributes = [
        "fashion_awareness_z",
        "charity_concern_z"
    ]

    target_correlations = {
        ("fashion_awareness_z",
         "donation_to_friends_or_family"): 0.12,

        ("charity_concern_z",
         "donation_to_charity"): 0.36
    }

    # --------------------------------------------------
    # 1. Validate target rates
    # --------------------------------------------------

    if set(target_pathway_rates) != set(pathway_names):
        raise ValueError(
            f"Target rates must contain exactly: {pathway_names}"
        )

    targets = np.array([
        target_pathway_rates[pathway]
        for pathway in pathway_names
    ], dtype=float)

    if (
        not np.isfinite(targets).all()
        or np.any(targets <= 0)
        or not np.isclose(targets.sum(), 1.0)
    ):
        raise ValueError(
            "Target pathway rates must be positive, "
            "finite, and sum to 1."
        )

    # --------------------------------------------------
    # 2. Prepare predictors
    # --------------------------------------------------

    X = garments[attributes].to_numpy(dtype=float)

    if not np.isfinite(X).all():
        raise ValueError(
            "Missing or non-finite attribute values."
        )

    if np.any(X.std(axis=0) == 0):
        raise ValueError(
            "At least one attribute has zero variance."
        )

    # --------------------------------------------------
    # 3. Calculate intercepts for target pathway rates
    # --------------------------------------------------

    def calculate_intercepts(beta):

        # Coefficients:
        # Rows = pathways
        # Columns = fashion awareness, charity concern

        coefficients = np.zeros((4, 2))

        coefficients[1, 1] = beta[1]  # Charity concern
        coefficients[2, 0] = beta[0]  # Fashion awareness

        linear_effect = X @ coefficients.T

        # Selling is the reference pathway, with intercept 0.
        def intercept_objective(intercepts):

            full_intercepts = np.append(intercepts, 0.0)

            logits = linear_effect + full_intercepts

            probabilities = softmax(logits, axis=1)

            loss = (
                np.mean(logsumexp(logits, axis=1))
                - np.dot(targets[:3], intercepts)
            )

            gradient = (
                probabilities[:, :3].mean(axis=0)
                - targets[:3]
            )

            return loss, gradient

        result = minimize(
            intercept_objective,
            x0=np.log(targets[:3] / targets[3]),
            method="L-BFGS-B",
            jac=True,
            options={
                "ftol": 1e-12,
                "gtol": 1e-10,
                "maxiter": 1000
            }
        )

        intercepts = np.append(result.x, 0.0)

        return coefficients, intercepts

    # --------------------------------------------------
    # 4. Define correlation objective
    # --------------------------------------------------

    X_correlations = X

    def objective_function(beta):

        coefficients, intercepts = calculate_intercepts(beta)

        logits = intercepts + X @ coefficients.T
        probabilities = softmax(logits, axis=1)

        achieved = calculate_disposal_pathway_correlations(
            X_correlations,
            probabilities
        )

        # Only the two specified correlations are calibrated.
        error_fashion = (
            achieved[0, 2] - 0.12
        )

        error_charity = (
            achieved[1, 1] - 0.36
        )

        return (
            error_fashion ** 2
            + error_charity ** 2
        )

    # --------------------------------------------------
    # 5. Optimize coefficients
    # --------------------------------------------------

    result = minimize(
        objective_function,
        x0=np.array([0.1, 0.1]),
        method="L-BFGS-B",
        bounds=[(0, 20), (0, 20)],
        options={
            "ftol": 1e-12,
            "maxiter": 1000
        }
    )

    if not result.success:
        raise RuntimeError(
            "Pathway model optimization failed: "
            f"{result.message}"
        )

    # --------------------------------------------------
    # 6. Calculate final calibrated parameters
    # --------------------------------------------------

    beta = result.x

    coefficients, intercepts = calculate_intercepts(beta)

    probabilities = softmax(
        intercepts + X @ coefficients.T,
        axis=1
    )

    achieved_correlations = (
        calculate_disposal_pathway_correlations(
            X,
            probabilities
        )
    )

    # --------------------------------------------------
    # 7. Create calibration diagnostics
    # --------------------------------------------------

    diagnostics = pd.DataFrame(
        index=[
            "fashion_awareness_z",
            "charity_concern_z"
        ],
        columns=[
            "donation_to_friends_or_family",
            "donation_to_charity"
        ],
        dtype=float
    )

    diagnostics.loc[
        "fashion_awareness_z",
        "donation_to_friends_or_family"
    ] = achieved_correlations[0, 2]

    diagnostics.loc[
        "charity_concern_z",
        "donation_to_charity"
    ] = achieved_correlations[1, 1]

    target_diagnostics = pd.DataFrame({
        "target_correlation": [0.12, 0.36],
        "achieved_correlation": [
            achieved_correlations[0, 2],
            achieved_correlations[1, 1]
        ]
    }, index=[
        "fashion_awareness_to_donation_to_friends_or_family",
        "charity_concern_to_donation_to_charity"
    ])

    calibration = {
        "target_pathway_rates": dict(
            zip(pathway_names, targets)
        ),
        "expected_pathway_rates": dict(
            zip(pathway_names, probabilities.mean(axis=0))
        ),
        "diagnostics": target_diagnostics,
        "population_size": len(garments),
        "objective_value": result.fun,
        "optimizer_success": result.success
    }

    return coefficients, intercepts, calibration

def save_sustainable_disposal_model_parameters(
    year,
    id_suffix,
    # Sustainable disposal model
    target_discard_rate,
    calibrated_beta,
    alpha,
    sustainable_calibration,
    sustainable_scaling_parameters,
    price_q25,
    price_q75,
    reference_recovery_rate,
    # Disposal pathway model
    target_pathway_rates,
    calibrated_pathway_coefficients,
    pathway_intercepts,
    pathway_calibration,
    pathway_scaling_parameters
):
    """
    Save sustainable disposal and disposal pathway model
    parameters in one CSV file.
    """

    rows = []

    def add_parameter(model, parameter, value):
        rows.append({
            "model": model,
            "parameter": parameter,
            "value": str(value)
        })

    # --------------------------------------------------
    # 1. Sustainable disposal model
    # --------------------------------------------------

    model = "sustainable_disposal"

    sustainable_parameters = {
        "year": year,
        "id_suffix": id_suffix,
        "target_discard_rate": target_discard_rate,
        "intercept": alpha,
        "coefficients": calibrated_beta.tolist(),
        "expected_discard_rate": (
            sustainable_calibration["expected_discard_rate"]
        ),
        "optimization_loss": (
            sustainable_calibration["objective_value"]
        ),
        "population_size": (
            sustainable_calibration["population_size"]
        ),
        "underwear_garments": (
            sustainable_calibration["underwear_garments"]
        ),
        "price_q25": price_q25,
        "price_q75": price_q75,
        "underwear_odds_multiplier": 3.34,
        "low_vs_high_price_odds_multiplier": 1.36,
        "reference_recovery_rate": reference_recovery_rate
    }

    for parameter, value in sustainable_parameters.items():
        add_parameter(model, parameter, value)

    for col, values in sustainable_scaling_parameters.items():
        add_parameter(model, col + "_mean", values["mean"])
        add_parameter(model, col + "_std", values["std"])

    for attribute, diagnostic in (
        sustainable_calibration["diagnostics"].iterrows()
    ):
        add_parameter(
            model,
            attribute + "_target_correlation",
            diagnostic["target_correlation"]
        )
        add_parameter(
            model,
            attribute + "_achieved_correlation",
            diagnostic["achieved_correlation"]
        )

    # --------------------------------------------------
    # 2. Disposal pathway model
    # --------------------------------------------------

    model = "disposal_pathways"

    pathway_parameters = {
        "coefficients": calibrated_pathway_coefficients.tolist(),
        "intercepts": pathway_intercepts.tolist(),
        "population_size": pathway_calibration["population_size"],
        "optimization_loss": pathway_calibration["objective_value"]
    }

    for parameter, value in pathway_parameters.items():
        add_parameter(model, parameter, value)

    for pathway, rate in target_pathway_rates.items():
        add_parameter(
            model,
            pathway + "_target_rate",
            rate
        )
        add_parameter(
            model,
            pathway + "_expected_rate",
            pathway_calibration["expected_pathway_rates"][pathway]
        )

    for col, values in pathway_scaling_parameters.items():
        add_parameter(model, col + "_mean", values["mean"])
        add_parameter(model, col + "_std", values["std"])

    for name, diagnostic in pathway_calibration["diagnostics"].iterrows():
        add_parameter(
            model,
            name + "_target_correlation",
            diagnostic["target_correlation"]
        )
        add_parameter(
            model,
            name + "_achieved_correlation",
            diagnostic["achieved_correlation"]
        )

    # --------------------------------------------------
    # 3. Save combined CSV
    # --------------------------------------------------

    filepath = calibration_results / f"disposal_pathways_{year}{id_suffix}.csv"

    pd.DataFrame(rows).to_csv(filepath, index=False)

def draw_disposal_pathway(
    results,
    model_file,
    convenience_data,
    year,
    random_number=39
):
    """
    Draw sustainable disposal outcomes and, conditional on
    sustainable disposal, the specific disposal pathway.

    Both models use parameters from the same CSV file.
    """

    rng = np.random.default_rng(random_number)

    # --------------------------------------------------
    # 1. Load saved model parameters
    # --------------------------------------------------

    saved = pd.read_csv(calibration_results / model_file)

    sustainable_parameters = dict(
        zip(
            saved.loc[
                saved["model"] == "sustainable_disposal",
                "parameter"
            ],
            saved.loc[
                saved["model"] == "sustainable_disposal",
                "value"
            ]
        )
    )

    pathway_parameters = dict(
        zip(
            saved.loc[
                saved["model"] == "disposal_pathways",
                "parameter"
            ],
            saved.loc[
                saved["model"] == "disposal_pathways",
                "value"
            ]
        )
    )

    # --------------------------------------------------
    # 2. Retrieve agents and garments
    # --------------------------------------------------

    agents = results[0]
    garments = results[1].copy()

    id_suffix = sustainable_parameters["id_suffix"]

    # --------------------------------------------------
    # 3. Map owner attributes to garments
    # --------------------------------------------------

    education_mapping = {
        "Below primary": 0,
        "Primary": 1,
        "Secondary": 2,
        "High school": 3,
        "Bachelor": 4,
        "Master": 5
    }

    if id_suffix == "-in":
        agents["education"] = agents["education_level"].map(
            education_mapping
        )

    owner_attributes = [
        "fashion_awareness",
        "environmental_awareness",
        "charity_concern"
    ]

    if id_suffix == "-in":
        owner_attributes += ["income", "education"]

    for attribute in owner_attributes:
        owner_values = agents.set_index("id")[attribute]

        garments[attribute] = garments["owner_id"].map(
            owner_values
        )

    # --------------------------------------------------
    # 4. Calculate garment price
    # --------------------------------------------------

    garments["price"] = (
        garments["within_type_price"]
        * garments["between_type_price"]
    )

    # --------------------------------------------------
    # 5. Normalize sustainable disposal predictors
    # --------------------------------------------------

    sustainable_attributes = [
        "fashion_awareness",
        "environmental_awareness",
        "quality",
        "price"
    ]

    if id_suffix == "-in":
        sustainable_attributes += ["income", "education"]

    for col in sustainable_attributes:

        mean = float(sustainable_parameters[col + "_mean"])
        std = float(sustainable_parameters[col + "_std"])

        if not np.isfinite(std) or std <= 0:
            raise ValueError(
                f"Invalid standard deviation for {col}."
            )

        garments[col + "_z"] = (garments[col] - mean) / std

    # --------------------------------------------------
    # 6. Calculate annual convenience adjustment
    # --------------------------------------------------

    reference_recovery_rate = float(
        sustainable_parameters["reference_recovery_rate"]
    )

    current_recovery_rate = float(
        convenience_data.loc[year, "recovery rate"]
    )

    convenience_change = (
        current_recovery_rate - reference_recovery_rate
    ) / reference_recovery_rate

    # --------------------------------------------------
    # 7. Draw sustainable disposal outcome
    # --------------------------------------------------

    discard_probabilities = predict_discard_probabilities(
        alpha=float(sustainable_parameters["intercept"]),
        beta=np.array(
            ast.literal_eval(
                sustainable_parameters["coefficients"]
            )
        ),
        garments=garments,
        id_suffix=id_suffix,
        price_q25=float(sustainable_parameters["price_q25"]),
        price_q75=float(sustainable_parameters["price_q75"]),
        convenience_change=convenience_change
    )

    garments["discard_probability"] = discard_probabilities

    garments["discard"] = rng.binomial(
        1,
        discard_probabilities
    )

    garments["sustainable_disposal_probability"] = (
        1 - garments["discard_probability"]
    )

    garments["sustainable_disposal"] = (
        1 - garments["discard"]
    )

    # --------------------------------------------------
    # 8. Identify sustainably disposed garments
    # --------------------------------------------------

    mask = garments["sustainable_disposal"].eq(1)

    # Initialise pathway columns
    pathway_names = [
        "recycling",
        "donation_to_charity",
        "donation_to_friends_or_family",
        "selling"
    ]

    for pathway in pathway_names:

        garments[pathway + "_probability"] = np.nan

        garments[pathway] = pd.Series(
            pd.NA,
            index=garments.index,
            dtype="Int64"
        )

    # --------------------------------------------------
    # 9. Calculate pathway probabilities and draw pathways
    # --------------------------------------------------

    if mask.any():

        pathway_attributes = [
            "fashion_awareness",
            "charity_concern"
        ]

        for col in pathway_attributes:

            mean = float(pathway_parameters[col + "_mean"])
            std = float(pathway_parameters[col + "_std"])

            if not np.isfinite(std) or std <= 0:
                raise ValueError(
                    f"Invalid standard deviation for {col}."
                )

            garments[col + "_z"] = (
                garments[col] - mean
            ) / std

        coefficients = np.array(
            ast.literal_eval(pathway_parameters["coefficients"]),
            dtype=float
        )

        intercepts = np.array(
            ast.literal_eval(pathway_parameters["intercepts"]),
            dtype=float
        )

        probabilities = predict_disposal_pathway_probabilities(
            coefficients=coefficients,
            intercepts=intercepts,
            garments=garments.loc[mask]
        )

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Pathway probabilities contain missing "
                "or non-finite values."
            )

        if not np.allclose(probabilities.sum(axis=1), 1.0):
            raise ValueError(
                "Pathway probabilities do not sum to 1."
            )

        # Save pathway probabilities
        for i, pathway in enumerate(pathway_names):
            garments.loc[
                mask,
                pathway + "_probability"
            ] = probabilities[:, i]

        # Draw one pathway for each sustainably disposed garment
        sampled_pathways = np.array([
            rng.choice(len(pathway_names), p=row)
            for row in probabilities
        ])

        for i, pathway in enumerate(pathway_names):
            garments.loc[mask, pathway] = (
                sampled_pathways == i
            ).astype(int)

    return agents, garments

def create_country_agents_and_garments(
    country,
    year,
    shared_parameters,
    country_parameters,
    creation_function,
    random_number=39
):
    """
    Create agents and garments using shared and country-specific
    parameters.
    """

    parameters = {
        **shared_parameters,
        **country_parameters[country]
    }

    return creation_function(
        year=year,
        random_number=random_number,
        **parameters
    )

def construct_lifespan_effects(
    garments_2018,
    agents_2018,
    lifespan_by_garment_type,
    output_file="lifespan_reference_parameters_2018.csv"
):
    """
    Constructs lifespan effects and adjusted baseline lifespans for each garment type
    using 2018 garment and agent data. Individual lifespan adjustments are calculated
    based on garment and owner characteristics, using effects from the literature.
    The average adjustments are used to correct the published baseline lifespans per
    garment type. The resulting reference parameters and category boundaries are saved
    to a CSV file for consistent use in subsequent simulation years.
    """
    # Work with copies
    garments = garments_2018.copy()
    agents = agents_2018.copy()
    lifespan = lifespan_by_garment_type.copy()

    # --------------------------------------------------
    # 1. Construct age groups
    # --------------------------------------------------

    agents["age_group"] = pd.cut(
        agents["age"],
        bins=[15, 30, 50, float("inf")],
        labels=["<29", "30-49", "50+"],
        right=False
    )

    # --------------------------------------------------
    # 2. Construct price categories (quartiles)
    # --------------------------------------------------

    garments["price"] = (
        garments["between_type_price"] *
        garments["within_type_price"]
    )

    garments["price_category"], price_bins = pd.qcut(
        garments["price"],
        q=4,
        labels=["low", "medium_low", "medium_high", "high"],
        retbins=True
    )

    # --------------------------------------------------
    # 3. Construct income categories (terciles)
    # --------------------------------------------------

    agents["income_category"], income_bins = pd.qcut(
        agents["income"],
        q=3,
        labels=["low", "middle", "high"],
        retbins=True
    )

    # --------------------------------------------------
    # 4. Construct fashion awareness categories (quintiles)
    # --------------------------------------------------

    agents["fashion_awareness_category"], fashion_bins = pd.qcut(
        agents["fashion_awareness"],
        q=5,
        labels=[0, 1, 2, 3, 4],
        retbins=True
    )

    agents["fashion_awareness_category"] = (
        agents["fashion_awareness_category"].astype(int)
    )

    # --------------------------------------------------
    # 5. Retrieve owner characteristics for each garment
    # --------------------------------------------------

    agent_variables = [
        "income_category",
        "fashion_awareness_category",
        "gender",
        "age_group",
        "purchased_pieces",
        "fashion_awareness",
        "repair_skills"
    ]

    agents_indexed = agents.set_index("id")

    for col in agent_variables:
        garments[col] = garments["owner_id"].map(
            agents_indexed[col]
        )

    # --------------------------------------------------
    # 6. Calculate individual lifespan effects
    # --------------------------------------------------

    garments["price_effect"] = garments["price_category"].map({
        "low": 0,
        "medium_low": 0.409,
        "medium_high": 0.871,
        "high": 2.039
    }).astype(float)

    garments["gender_effect"] = np.where(
        garments["gender"] == "women",
        -0.361,
        0
    )

    garments["age_effect"] = garments["age_group"].map({
        "<29": 0,
        "30-49": 0.103,
        "50-64": 1.238
    }).fillna(0)

    garments["income_effect"] = garments["income_category"].map({
        "low": 0,
        "middle": -0.938,
        "high": -0.318
    }).astype(float)

    garments["occasionality_effect"] = np.where(
        garments["occasionality"] == 1,
        0.5,
        0
    )

    garments["disposal_reason_effect"] = garments[
        "disposal_reason"
    ].map({
        "quality": 0,
        "fashion": 0.24,
        "fit": 0.66
    }).fillna(0)

    garments["purchased_pieces_effect"] = (
        -0.044 * garments["purchased_pieces"]
    )

    garments["fashion_awareness_effect"] = (
        -0.651 * garments["fashion_awareness_category"]
    )

    garments["repair_skills_effect"] = (
        0.054 * garments["repair_skills"]
    )

    garments["repair_effect"] = np.where(
        garments["repair"] == 1,
        1.3,
        0
    )

    # --------------------------------------------------
    # 7. Calculate total lifespan adjustment
    # --------------------------------------------------

    effect_columns = [
        "price_effect",
        "gender_effect",
        "age_effect",
        "income_effect",
        "occasionality_effect",
        "disposal_reason_effect",
        "purchased_pieces_effect",
        "fashion_awareness_effect",
        "repair_skills_effect",
        "repair_effect"
    ]

    garments["lifespan_adjustment"] = garments[
        effect_columns
    ].sum(axis=1)

    # --------------------------------------------------
    # 8. Calculate average lifespan adjustment per garment type
    # --------------------------------------------------

    average_lifespan_adjustment = (
        garments.groupby("garment_type")["lifespan_adjustment"]
        .mean()
        .reset_index()
        .rename(columns={
            "lifespan_adjustment": "average_lifespan_adjustment"
        })
    )

    # --------------------------------------------------
    # 9. Calculate adjusted baseline lifespan
    # --------------------------------------------------

    lifespan = lifespan.merge(
        average_lifespan_adjustment,
        on="garment_type",
        how="left"
    )

    lifespan["adjusted_baseline_lifespan"] = (
        lifespan["Average lifespan"]
        - lifespan["average_lifespan_adjustment"]
    )

    # --------------------------------------------------
    # 10. Save category boundaries and adjusted baselines
    # --------------------------------------------------

    reference_parameters = []

    # Price boundaries
    for i, value in enumerate(price_bins):
        reference_parameters.append({
            "parameter": f"price_bin_{i}",
            "value": value
        })

    # Income boundaries
    for i, value in enumerate(income_bins):
        reference_parameters.append({
            "parameter": f"income_bin_{i}",
            "value": value
        })

    # Fashion awareness boundaries
    for i, value in enumerate(fashion_bins):
        reference_parameters.append({
            "parameter": f"fashion_awareness_bin_{i}",
            "value": value
        })

    # Adjusted baseline lifespan per garment type
    for _, row in lifespan.iterrows():
        reference_parameters.append({
            "parameter": f"adjusted_baseline_{row['garment_type']}",
            "value": row["adjusted_baseline_lifespan"]
        })

    reference_parameters = pd.DataFrame(reference_parameters)

    reference_parameters.to_csv(
        calibration_results / output_file,
        index=False
    )

def calculate_expected_lifespan(
    garments,
    agents,
    reference_file=calibration_results / "lifespan_reference_parameters_2018.csv"
):
    """
    Calculates the expected lifespan of each garment based on its characteristics
    and the characteristics of its owner. The calculation uses adjusted baseline
    lifespans and reference category boundaries derived from 2018 data, combined
    with individual lifespan effects. The expected lifespan is constrained to a
    minimum of 0.5 years to prevent unrealistically short or negative lifespans.

    Returns the garments DataFrame with the calculated expected lifespan and
    intermediate variables.
    """
    # --------------------------------------------------
    # 1. Load 2018 reference parameters
    # --------------------------------------------------

    saved = pd.read_csv(reference_file)
    parameters = dict(zip(saved["parameter"], saved["value"]))

    # Retrieve category boundaries
    price_bins = np.array([
        parameters[f"price_bin_{i}"] for i in range(5)
    ])

    income_bins = np.array([
        parameters[f"income_bin_{i}"] for i in range(4)
    ])

    fashion_bins = np.array([
        parameters[f"fashion_awareness_bin_{i}"] for i in range(6)
    ])

    # Retrieve adjusted baseline lifespans
    baseline_parameters = {
        key.replace("adjusted_baseline_", "", 1): value
        for key, value in parameters.items()
        if key.startswith("adjusted_baseline_")
    }

    # Work with copies
    garments = garments.copy()
    agents = agents.copy()

    # --------------------------------------------------
    # 2. Construct age groups
    # --------------------------------------------------

    agents["age_group"] = pd.cut(
        agents["age"],
        bins=[15, 30, 50, float("inf")],
        labels=["<29", "30-49", "50-64"],
        right=False
    )

    # --------------------------------------------------
    # 3. Construct price categories using 2018 boundaries
    # --------------------------------------------------

    garments["price"] = (
        garments["between_type_price"] *
        garments["within_type_price"]
    )

    price_bins[0] = -np.inf
    price_bins[-1] = np.inf

    garments["price_category"] = pd.cut(
        garments["price"],
        bins=price_bins,
        labels=["low", "medium_low", "medium_high", "high"],
        include_lowest=True
    )

    # --------------------------------------------------
    # 4. Construct income categories using 2018 boundaries
    # --------------------------------------------------

    income_bins[0] = -np.inf
    income_bins[-1] = np.inf

    agents["income_category"] = pd.cut(
        agents["income"],
        bins=income_bins,
        labels=["low", "middle", "high"],
        include_lowest=True
    )

    # --------------------------------------------------
    # 5. Construct fashion awareness categories
    #    using 2018 boundaries
    # --------------------------------------------------

    fashion_bins[0] = -np.inf
    fashion_bins[-1] = np.inf

    agents["fashion_awareness_category"] = pd.cut(
        agents["fashion_awareness"],
        bins=fashion_bins,
        labels=[0, 1, 2, 3, 4],
        include_lowest=True
    ).astype("Int64")

    # --------------------------------------------------
    # 6. Retrieve owner characteristics for each garment
    # --------------------------------------------------

    agent_variables = [
        "income_category",
        "fashion_awareness_category",
        "gender",
        "age_group",
        "purchased_pieces",
        "fashion_awareness",
        "repair_skills"
    ]

    agents_indexed = agents.set_index("id")

    for col in agent_variables:
        garments[col] = garments["owner_id"].map(
            agents_indexed[col]
        )

    # --------------------------------------------------
    # 7. Calculate individual lifespan effects
    # --------------------------------------------------

    # Price
    garments["price_effect"] = garments["price_category"].map({
        "low": 0,
        "medium_low": 0.409,
        "medium_high": 0.871,
        "high": 2.039
    }).astype(float)

    # Gender
    garments["gender_effect"] = np.where(
        garments["gender"] == "women",
        -0.361,
        0
    )

    # Age group
    garments["age_effect"] = garments["age_group"].map({
        "<29": 0,
        "30-49": 0.103,
        "50-64": 1.238
    }).fillna(0)

    # Income
    garments["income_effect"] = garments["income_category"].map({
        "low": 0,
        "middle": -0.938,
        "high": -0.318
    }).fillna(0)

    # Occasionality
    garments["occasionality_effect"] = np.where(
        garments["occasionality"] == 1,
        0.5,
        0
    )

    # Disposal reason
    garments["disposal_reason_effect"] = garments[
        "disposal_reason"
    ].map({
        "quality": 0,
        "fashion": 0.24,
        "fit": 0.66
    }).fillna(0)

    # Purchased pieces
    garments["purchased_pieces_effect"] = (
        -0.044 * garments["purchased_pieces"]
    )

    # Fashion awareness
    garments["fashion_awareness_effect"] = (
        -0.651 * garments["fashion_awareness_category"].astype(float)
    )

    # Repair skills
    garments["repair_skills_effect"] = (
        0.054 * garments["repair_skills"]
    )

    # Repair
    garments["repair_effect"] = np.where(
        garments["repair"] == 1,
        1.3,
        0
    )

    # --------------------------------------------------
    # 8. Calculate total individual lifespan adjustment
    # --------------------------------------------------

    effect_columns = [
        "price_effect",
        "gender_effect",
        "age_effect",
        "income_effect",
        "occasionality_effect",
        "disposal_reason_effect",
        "purchased_pieces_effect",
        "fashion_awareness_effect",
        "repair_skills_effect",
        "repair_effect"
    ]

    garments["lifespan_adjustment"] = garments[
        effect_columns
    ].sum(axis=1)

    # --------------------------------------------------
    # 9. Retrieve adjusted 2018 baseline lifespan
    # --------------------------------------------------

    garments["adjusted_baseline_lifespan"] = (
        garments["garment_type"].map(baseline_parameters)
    )

    # --------------------------------------------------
    # 10. Calculate expected lifespan
    # --------------------------------------------------

    garments["expected_lifespan"] = (
        garments["adjusted_baseline_lifespan"]
        + garments["lifespan_adjustment"]
    ).clip(lower=0.5)

    return garments


def calculate_country_disposal_rates(
    country,
    years,
    shared_parameters,
    country_parameters,
    creation_function,
    repair_model_file,
    disposal_reason_model_file,
    disposal_pathway_model_file,
    convenience_data,
    garment_quality_distribution,
    random_number=39
):
    """
    Calculate annual mass-based garment disposal rates for a specific country.

    Disposal rates are weighted by the average mass of each garment type.

    Returns
    -------
    pd.DataFrame
        Annual mass-based disposal rates (percentages),
        with years as the index and disposal outcomes as columns.
    """

    disposal_columns = [
        "repair",
        "discard",
        "sustainable_disposal",
        "recycling",
        "donation_to_charity",
        "donation_to_friends_or_family",
        "selling"
    ]

    annual_rates = []

    for i, year in enumerate(years):

        # Use different random seeds for each year and model
        seed = random_number + i * 10

        # 1. Create agents and garments
        results = create_country_agents_and_garments(
            country=country,
            year=year,
            shared_parameters=shared_parameters,
            country_parameters=country_parameters,
            creation_function=creation_function,
            random_number=seed
        )

        # 2. Draw disposal reasons
        results = draw_disposal_reasons(
            results=results,
            model_file=disposal_reason_model_file,
            random_number=seed + 1
        )

        # 3. Draw repair outcomes
        results = draw_repair(
            results=results,
            model_file=repair_model_file,
            random_number=seed + 2
        )

        # 4. Draw disposal outcomes and pathways
        results = draw_disposal_pathway(
            results=results,
            model_file=disposal_pathway_model_file,
            convenience_data=convenience_data,
            year=year,
            random_number=seed + 3
        )

        # 5. Calculate mass-based disposal rates
        garments = results[1].copy()

        # Map average garment weight and convert grams to kg
        garments["garment_weight"] = (
            garments["garment_type"].map(
                garment_quality_distribution["average_weight"]
            ) / 1000
        )

        # Calculate total garment mass
        total_mass = garments["garment_weight"].sum()

        # Calculate mass assigned to each disposal outcome
        rates = (
            garments[disposal_columns]
            .fillna(0)
            .mul(garments["garment_weight"], axis=0)
            .sum()
            / total_mass
        )

        annual_rates.append(rates)

    # 6. Create annual DataFrame
    disposal_rates = pd.DataFrame(
        annual_rates,
        index=years
    )

    disposal_rates.index.name = "year"

    # Convert rates to percentages
    disposal_rates = disposal_rates * 100

    return disposal_rates

def plot_disposal_rates(disposal_rates, country):

    years = disposal_rates.index

    # --------------------------------------------------
    # 1. Repair rate over time
    # --------------------------------------------------

    plt.figure(figsize=(9, 5))

    plt.plot(
        years,
        disposal_rates["repair"],
        marker="o",
        linewidth=2,
        label="Repair"
    )

    plt.title(f"Repair rate over time - {country}")
    plt.xlabel("Year")
    plt.ylabel("Rate (%)")
    plt.xticks(years)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


    # --------------------------------------------------
    # 2. Sustainable disposal vs discard
    # --------------------------------------------------

    plt.figure(figsize=(9, 5))

    plt.stackplot(
        years,
        disposal_rates["discard"],
        disposal_rates["sustainable_disposal"],
        labels=["Discard", "Sustainable disposal"],
        alpha=0.8
    )

    plt.title(f"Disposal outcomes over time - {country}")
    plt.xlabel("Year")
    plt.ylabel("Rate (%)")
    plt.xticks(years)
    plt.ylim(0, 100)
    plt.grid(axis="y", alpha=0.3)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------
    # 3. Specific disposal pathways over time
    # --------------------------------------------------

    pathways = [
        "discard",
        "recycling",
        "donation_to_friends_or_family",
        "donation_to_charity",
        "selling"
    ]

    pathway_labels = [
        "Discard",
        "Recycling",
        "Donation to friends and family",
        "Donation to charity",
        "Selling"
    ]

    plt.figure(figsize=(11, 6))

    plt.stackplot(
        years,
        *[disposal_rates[pathway] for pathway in pathways],
        labels=pathway_labels,
        alpha=0.8
    )

    plt.title(f"Disposal pathways over time - {country}")
    plt.xlabel("Year")
    plt.ylabel("Rate (%)")
    plt.xticks(years)
    plt.ylim(0, 100)
    plt.grid(axis="y", alpha=0.3)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.show()


def calculate_country_lifespan_distribution(
    country,
    years,
    shared_parameters,
    country_parameters,
    creation_function,
    repair_model_file,
    disposal_reason_model_file,
    garment_quality_distribution,
    random_number=39,
    percentile_step=1
):
    """
    Calculate the annual mass-weighted distribution of expected garment
    lifespans for a specific country.

    For each year:
    1. Create agents and garments.
    2. Draw disposal reasons.
    3. Draw repair outcomes.
    4. Calculate the expected lifespan of each garment.
    5. Calculate mass-weighted lifespan percentiles.

    Returns
    -------
    pd.DataFrame
        Annual mass-weighted lifespan distributions, with years as the
        index and percentiles as columns.
    """

    percentiles = np.arange(
        0,
        100 + percentile_step,
        percentile_step
    )

    annual_distributions = []

    for i, year in enumerate(years):

        seed = random_number + i * 10

        # 1. Create agents and garments
        results = create_country_agents_and_garments(
            country=country,
            year=year,
            shared_parameters=shared_parameters,
            country_parameters=country_parameters,
            creation_function=creation_function,
            random_number=seed
        )

        # 2. Draw disposal reasons
        results = draw_disposal_reasons(
            results=results,
            model_file=disposal_reason_model_file,
            random_number=seed + 1
        )

        # 3. Draw repair outcomes
        results = draw_repair(
            results=results,
            model_file=repair_model_file,
            random_number=seed + 2
        )

        # 4. Calculate expected lifespan
        garments = calculate_expected_lifespan(
            garments=results[1],
            agents=results[0]
        )

        # 5. Map average garment weight (convert grams to kg)
        garment_weights = (
            garments["garment_type"].map(
                garment_quality_distribution["average_weight"]
            ) / 1000
        )

        # Keep only observations with valid lifespan and weight
        valid = (
            garments["expected_lifespan"].notna()
            & garment_weights.notna()
            & (garment_weights > 0)
        )

        lifespans = garments.loc[
            valid, "expected_lifespan"
        ].to_numpy()

        weights = garment_weights[valid].to_numpy()

        # 6. Calculate mass-weighted lifespan percentiles
        lifespan_percentiles = np.percentile(
            lifespans,
            percentiles,
            weights=weights,
            method="inverted_cdf"
        )

        annual_distributions.append(lifespan_percentiles)

    # 7. Create DataFrame
    lifespan_distribution = pd.DataFrame(
        annual_distributions,
        index=years,
        columns=percentiles
    )

    lifespan_distribution.index.name = "year"

    return lifespan_distribution

def plot_lifespan_results(lifespan_distribution, country):

    years = lifespan_distribution.index
    percentiles = lifespan_distribution.columns.astype(float)

    # --------------------------------------------------
    # 1. Cumulative distribution curves
    # --------------------------------------------------

    plt.figure(figsize=(10, 6))

    colors = plt.cm.Blues(
        np.linspace(0.3, 0.9, len(years))
    )

    for year, color in zip(years, colors):

        plt.plot(
            lifespan_distribution.loc[year].values,
            percentiles,
            color=color,
            label=str(year),
            linewidth=2.5
        )

    plt.title(f"Expected garment lifespan distribution - {country}")
    plt.xlabel("Expected lifespan (years)")
    plt.ylabel("Cumulative percentage (%)")
    plt.xlim(left=0)
    plt.ylim(0, 100)
    plt.grid(alpha=0.3)
    plt.legend(title="Year")
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------
    # 2. Average and median lifespan over time
    # --------------------------------------------------

    average_lifespan = lifespan_distribution.apply(
        lambda row: np.trapezoid(
            row.values,
            percentiles / 100
        ),
        axis=1
    )

    median_lifespan = lifespan_distribution[50.0]

    plt.figure(figsize=(10, 6))

    plt.plot(
        years,
        average_lifespan,
        marker="o",
        linewidth=2,
        label="Average lifespan"
    )

    plt.plot(
        years,
        median_lifespan,
        marker="o",
        linewidth=2,
        label="Median lifespan"
    )

    plt.title(f"Average and median garment lifespan - {country}")
    plt.xlabel("Year")
    plt.ylabel("Expected lifespan (years)")
    plt.xticks(years)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

def compare_lifespan_results(
    netherlands_distribution,
    india_distribution
):

    # --------------------------------------------------
    # 1. Cumulative distribution curves (every 5 years)
    # --------------------------------------------------

    plt.figure(figsize=(11, 6))

    nl_years = netherlands_distribution.index
    india_years = india_distribution.index

    percentiles = netherlands_distribution.columns.astype(float)

    # Select every fifth year
    nl_selected_years = nl_years[::5]
    india_selected_years = india_years[::5]

    # Blue shades for the Netherlands
    blues = plt.cm.Blues(
        np.linspace(0.3, 0.9, len(nl_selected_years))
    )

    # Red shades for India
    reds = plt.cm.Reds(
        np.linspace(0.3, 0.9, len(india_selected_years))
    )

    # Netherlands
    for year, color in zip(nl_selected_years, blues):

        plt.plot(
            netherlands_distribution.loc[year].values,
            percentiles,
            color=color,
            linewidth=2.5,
            label=f"Netherlands {year}"
        )

    # India
    for year, color in zip(india_selected_years, reds):

        plt.plot(
            india_distribution.loc[year].values,
            percentiles,
            color=color,
            linewidth=2.5,
            label=f"India {year}"
        )

    plt.title("Expected garment lifespan distribution")
    plt.xlabel("Expected lifespan (years)")
    plt.ylabel("Cumulative percentage (%)")
    plt.xlim(left=0)
    plt.ylim(0, 100)
    plt.grid(alpha=0.3)
    plt.legend(title="Country and year")
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------
    # 2. Average and median lifespan over time
    # --------------------------------------------------

    percentiles_nl = netherlands_distribution.columns.astype(float)
    percentiles_india = india_distribution.columns.astype(float)

    # Calculate average lifespan
    nl_average = netherlands_distribution.apply(
        lambda row: np.trapezoid(
            row.values,
            percentiles_nl / 100
        ),
        axis=1
    )

    india_average = india_distribution.apply(
        lambda row: np.trapezoid(
            row.values,
            percentiles_india / 100
        ),
        axis=1
    )

    # Calculate median lifespan
    nl_median = netherlands_distribution[50.0]
    india_median = india_distribution[50.0]

    # Calculate linear trends for average lifespan
    nl_trend = np.poly1d(
        np.polyfit(nl_years.astype(float), nl_average, 1)
    )

    india_trend = np.poly1d(
        np.polyfit(india_years.astype(float), india_average, 1)
    )

    plt.figure(figsize=(10, 6))

    # Netherlands
    plt.plot(
        nl_years,
        nl_average,
        color="blue",
        marker="o",
        linewidth=2.5,
        label="Netherlands - Average"
    )

    plt.plot(
        nl_years,
        nl_median,
        color="blue",
        marker="o",
        linewidth=2.5,
        linestyle="--",
        label="Netherlands - Median"
    )

    # India
    plt.plot(
        india_years,
        india_average,
        color="red",
        marker="o",
        linewidth=2.5,
        label="India - Average"
    )

    plt.plot(
        india_years,
        india_median,
        color="red",
        marker="o",
        linewidth=2.5,
        linestyle="--",
        label="India - Median"
    )

    # Plot trend lines for average lifespan
    plt.plot(
        nl_years,
        nl_trend(nl_years.astype(float)),
        color="blue",
        linestyle=":",
        linewidth=2.5,
        label="Netherlands average trend"
    )

    plt.plot(
        india_years,
        india_trend(india_years.astype(float)),
        color="red",
        linestyle=":",
        linewidth=2.5,
        label="India average trend"
    )

    plt.title("Average and median garment lifespan by country")
    plt.xlabel("Year")
    plt.ylabel("Expected lifespan (years)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()