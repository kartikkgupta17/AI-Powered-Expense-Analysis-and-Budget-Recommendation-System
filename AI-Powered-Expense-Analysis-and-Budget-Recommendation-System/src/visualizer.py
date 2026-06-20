import plotly.express as px

class Visualizer:

    def monthly_bar(self, trend_df):
        fig = px.bar(
            trend_df,
            x='month',
            y='amount',
            title='📈 Monthly Total Spending',
            labels={'amount': 'Amount (₹)', 'month': 'Month'},
            color='amount',
            color_continuous_scale='Blues'
        )

        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='#0f172a',
            plot_bgcolor='#0f172a',
            font=dict(color='white'),
            title_font_size=22,
            title_x=0.05
        )

        return fig

    def category_pie(self, cat_df):
        fig = px.pie(
            cat_df,
            names='category',
            values='amount',
            title='🍩 Spending by Category',
            hole=0.60,
            color_discrete_sequence=[
                '#38bdf8',
                '#8b5cf6',
                '#22c55e',
                '#f97316',
                '#ef4444',
                '#14b8a6',
                '#eab308'
            ]
        )

        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='#0f172a',
            plot_bgcolor='#0f172a',
            font=dict(color='white'),
            title_font_size=22,
            title_x=0.05
        )

        return fig

    def category_bar(self, cat_df):
        fig = px.bar(
            cat_df.sort_values('amount'),
            x='amount',
            y='category',
            orientation='h',
            title='📊 Category-wise Expenditure',
            labels={
                'amount': 'Amount (₹)',
                'category': 'Category'
            },
            color='amount',
            color_continuous_scale='Turbo'
        )

        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='#0f172a',
            plot_bgcolor='#0f172a',
            font=dict(color='white'),
            title_font_size=22,
            title_x=0.05
        )

        return fig

    def daily_line(self, df):
        daily = df.groupby('date')['amount'].sum().reset_index()

        fig = px.line(
            daily,
            x='date',
            y='amount',
            title='📅 Daily Spending Trend',
            labels={
                'amount': 'Amount (₹)',
                'date': 'Date'
            }
        )

        fig.update_traces(
            line=dict(
                color='#38bdf8',
                width=4
            )
        )

        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='#0f172a',
            plot_bgcolor='#0f172a',
            font=dict(color='white'),
            title_font_size=22,
            title_x=0.05
        )

        return fig

    def daywise_bar(self, daywise_df):
        fig = px.bar(
            daywise_df,
            x='day_of_week',
            y='amount',
            title='📆 Spending by Day of Week',
            labels={
                'amount': 'Amount (₹)',
                'day_of_week': 'Day'
            },
            color='amount',
            color_continuous_scale='Plasma'
        )

        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='#0f172a',
            plot_bgcolor='#0f172a',
            font=dict(color='white'),
            title_font_size=22,
            title_x=0.05
        )

        return fig