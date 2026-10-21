import numpy as np

def draw_age_and_gender(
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
    sampled_categories = np.random.choice(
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
    return np.random.choice(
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

def draw_income(
    year,
    age,
    gender,
    income_distributions
):
    """
    Randomly assign an income based on year, age group, and gender.

    The income percentile is randomly drawn between 0 and 1.
    Available percentile values are interpolated, while values
    below p5 and above p95 are linearly extrapolated.
    """

    # Map exact age to the age groups used in the income data
    age_group = get_income_age_group(age)

    # Select the income distribution for the requested year
    distribution = income_distributions[year]

    percentiles = np.array([
        0.05, 0.15, 0.25, 0.35, 0.45,
        0.55, 0.65, 0.75, 0.85, 0.95
    ])

    # Select the income values for the agent's age group and gender
    incomes = np.array([
        distribution.loc["p05", (age_group, gender)],
        distribution.loc["p15", (age_group, gender)],
        distribution.loc["p25", (age_group, gender)],
        distribution.loc["p35", (age_group, gender)],
        distribution.loc["p45", (age_group, gender)],
        distribution.loc["p55", (age_group, gender)],
        distribution.loc["p65", (age_group, gender)],
        distribution.loc["p75", (age_group, gender)],
        distribution.loc["p85", (age_group, gender)],
        distribution.loc["p95", (age_group, gender)],
    ])

    # Draw the agent's position in the income distribution
    u = np.random.uniform(0, 1)

    # Extrapolate below p5 using the p5-p15 slope
    if u < 0.05:
        slope = (incomes[1] - incomes[0]) / (0.15 - 0.05)
        income = incomes[0] + slope * (u - 0.05)

    # Interpolate between the available percentile values
    elif u <= 0.95:
        income = np.interp(
            u,
            percentiles,
            incomes
        )

    # Extrapolate above p95 using the p85-p95 slope
    else:
        slope = (incomes[-1] - incomes[-2]) / (0.95 - 0.85)
        income = incomes[-1] + slope * (u - 0.95)

    # Make sure to have no negative incomes and round
    return round(max(0, income))

def get_income_age_group(age):
    """
    Helper function to map an agent's exact age to the age group
    used in the income distribution data.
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
    elif age < 75:
        return "65-75"
    elif age < 85:
        return "75-85"
    else:
        return "85+"

def draw_environmental_awareness(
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
    awareness = np.random.normal(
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
    concern = np.random.normal(
        loc=yearly_mean,
        scale=1
    )

    return round(concern, 2)

def draw_fashion_awareness(
    year,
    age,
    gender,
    fashion_awareness,
):
    """
    Randomly assign an individual's fashion awareness value.

    Fashion awareness represents the percentage of income spent
    on clothing. The mean value is determined by year, age group,
    and gender. Individual heterogeneity is introduced using a
    lognormal distribution calibrated to the observed relative
    variation in clothing expenditure.
    """

    # Map exact age to the age groups used in the fashion awareness data
    age_group = get_fashion_age_group(age)

    # Select the mean fashion awareness for the agent
    yearly_mean = fashion_awareness.loc[
        year,
        (age_group, gender)
    ]

    # Coefficient of variation based on CBS clothing expenditure data
    cv = 5.7 / 4.2

    # Convert the coefficient of variation to lognormal parameters
    sigma_log = np.sqrt(
        np.log(1 + cv**2)
    )

    mu_log = (
        np.log(yearly_mean)
        - 0.5 * sigma_log**2
    )

    # Draw individual fashion awareness
    awareness = np.random.lognormal(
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
    repair_skill_latent_means
):
    """
    Randomly assign an individual's latent repair-skill score
    based on year, age group, and gender.
    """

    age_group = get_repair_age_group(age)

    yearly_mean = repair_skill_latent_means.loc[
        year,
        (age_group, gender)
    ]

    repair_skill = np.random.normal(
        loc=yearly_mean,
        scale=1
    )

    return round(repair_skill, 2)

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
    relative_garment_purchases
):
    # Determine age group
    if age < 25:
        age_group = "15-24"
    elif age < 40:
        age_group = "25-39"
    elif age < 55:
        age_group = "40-54"
    else:
        age_group = "55-70"

    # Get purchase distribution for this age group and gender
    distribution = purchase_percentiles.loc[age_group, gender]

    # Draw a random percentile and interpolate the number of pieces
    percentile = np.random.uniform(0, 1)
    pieces = np.interp(
        percentile,
        distribution.index.to_numpy(),
        distribution.to_numpy()
    )

    # Adjust for yearly differences in garment purchases
    relative_score = relative_garment_purchases.loc[year, "normalized quantity per person"]
    adjusted_pieces = pieces * relative_score

    # Round only after applying the yearly adjustment
    return round(adjusted_pieces)

def draw_garment_type(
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

    garment_type = np.random.choice(
        garment_types,
        p=probabilities
    )

    return garment_type


def draw_occasionality(garment_type, occasionality_by_garment_type):
    """
    Randomly determine whether a garment is for casual (0) or occasional (1) wear.

    Each garment has a probability of being occasional wear based on the garment type.
    """
    
    occasional_prob = occasionality_by_garment_type.loc[
        garment_type, "occasional"
    ] / 100

    occasionality = np.random.choice(
        [1, 0],
        p=[occasional_prob, 1-occasional_prob]
    )
    
    return occasionality

def draw_brand():
    """
    Randomly determine whether a garment is a designer/luxury brand.

    Each garment has a 16% probability of being a designer/luxury brand
    and an 84% probability of not being one.
    """

    brand = np.random.choice(
        [1, 0],
        p=[0.16, 0.84]
    )

    return brand

def draw_within_price(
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

    sigma_log = np.sqrt(np.log1p(cv**2))
    mu_log = -0.5 * sigma_log**2

    within_factor = np.random.lognormal(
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

    individual_deviation = np.random.normal(
        loc=0,
        scale=cv
    )

    garment_quality = (
        baseline_quality
        + individual_deviation
    )

    return garment_quality

def draw_garment_fit(garment_type, gender, base_garment_fit_distribution, garment_fit_percentiles):
    # 1. Get baseline risk for garment type and gender
    gender_col = f"{gender.lower()}_base_risk"
    base_risk = base_garment_fit_distribution.loc[garment_type, gender_col]

    # 2. Draw a random percentile
    u = np.random.uniform(0, 1)

    # 3. Get the gender-specific percentile distribution
    df = garment_fit_percentiles[
        garment_fit_percentiles["gender"] == gender.capitalize()
    ].sort_values("percentile")

    percentiles = np.r_[0, df["percentile"].to_numpy(), 1]
    values = np.r_[-1, df["value"].to_numpy(), 1]

    # 4. Interpolate to get heterogeneity
    heterogeneity = np.interp(u, percentiles, values)

    # 5. Combine baseline risk and heterogeneity
    return base_risk + heterogeneity