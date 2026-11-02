import numpy as np
import pandas as pd
import re
from scipy.optimize import minimize
import ast

def draw_age_and_gender(
    rng,
    n_agents,
    year,
    age_gender_distribution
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
    rng,
    year,
    age,
    gender,
    education_distributions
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

def draw_income(rng, year, age, gender, income_distributions):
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
    rng,
    year,
    gender,
    environmental_awareness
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
    rng,
    year,
    charity_concern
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
    rng,
    year,
    age,
    gender,
    fashion_awareness,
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
        rng,
        year,
        age,
        gender,
        repair_skill_fractions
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
    rng,
    age,
    gender,
    year,
    purchase_percentiles,
    relative_garment_purchases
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
    rng,
    gender,
    wardrobe_distribution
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


def draw_occasionality(rng, garment_type, occasionality_by_garment_type):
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
    rng,
    year,
    garment_type,
    brand,
    garment_price_distribution,
    garment_price_per_year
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
    rng,
    year,
    garment_type,
    gender,
    garment_quality_per_year,
    garment_quality_distribution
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
    rng,
    garment_type,
    gender,
    base_garment_fit_distribution,
    garment_fit_percentiles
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

def build_disposal_model(creation_function, year, shared_parameters, country_parameters, targets, effects):
    """
    Build and calibrate a disposal model combining garment data from the
    Netherlands and India. The model estimates disposal probabilities for
    quality, fit, and fashion based on garment characteristics and specified
    target shares.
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
    # 3. Normalize the variables
    # --------------------------------------------------

    columns = ["fashion_awareness", "fit", "quality"]
    scaling_parameters = {}

    for col in columns:
        mean = garments[col].mean()
        std = garments[col].std()

        if std == 0 or pd.isna(std):
            raise ValueError(f"Cannot normalize {col}: standard deviation is zero or missing.")

        scaling_parameters[col] = {
            "mean": mean,
            "std": std
        }

        garments[col + "_z"] = (garments[col] - mean) / std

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

    probabilities = predict_disposal_probabilities(
        intercepts, effects, F, P, Q
    )

    garments["p_quality"] = probabilities[:, 0]
    garments["p_fit"] = probabilities[:, 1]
    garments["p_fashion"] = probabilities[:, 2]

    # --------------------------------------------------
    # 7. Save model parameters
    # --------------------------------------------------

    save_model_parameters(
        year, targets, effects, intercepts,
        optimization_loss, scaling_parameters
    )

def predict_disposal_probabilities(intercepts, effects, F, P, Q):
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

        predicted = predict_disposal_probabilities(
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

def save_model_parameters(
    year,
    targets,
    effects,
    intercepts,
    optimization_loss,
    scaling_parameters
):
    """
    Save model parameters and normalization values to a CSV file.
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
        f"disposal_model_{year}.csv",
        index=False
    )

def draw_disposal_reasons(rng, results, model_file="disposal_model_2022.csv"):
    """
    Assign a disposal reason to each garment by sampling from probabilities
    calculated using the calibrated disposal model. The saved model parameters
    and 2022 normalization values are used to ensure consistency across years.
    """

    # 1. Load saved model parameters
    saved = pd.read_csv(model_file)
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
        "repair_skills_effect"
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
        output_file,
        index=False
    )

def calculate_expected_lifespan(
    garments,
    agents,
    reference_file="lifespan_reference_parameters_2018.csv"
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
        "repair_skills_effect"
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
