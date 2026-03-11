# 🦜️🔗 LangGraphGo

[![go.dev reference](https://img.shields.io/badge/go.dev-reference-007d9c?logo=go&logoColor=white&style=flat-square)](https://pkg.go.dev/github.com/tmc/langgraphgo)


## Quick Start


This is a simple example of how to use the library to create a simple chatbot that uses OpenAI to generate responses.

```go
import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/tmc/langchaingo/llms"
	"github.com/tmc/langchaingo/llms/openai"
	"github.com/tmc/langchaingo/schema"
	"github.com/tmc/langgraphgo/graph"
)

func main() {
	model, err := openai.New()
	if err != nil {
		panic(err)
	}

	g := graph.NewMessageGraph()

	g.AddNode("oracle", func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
		r, err := model.GenerateContent(ctx, state, llms.WithTemperature(0.0))
		if err != nil {
			return nil, err
		}
		return append(state,
			llms.TextParts(schema.ChatMessageTypeAI, r.Choices[0].Content),
		), nil

	})
	g.AddNode(graph.END, func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
		return state, nil
	})

	g.AddEdge("oracle", graph.END)
	g.SetEntryPoint("oracle")

	runnable, err := g.Compile()
	if err != nil {
		panic(err)
	}

	ctx := context.Background()
	// Let's run it!
	res, err := runnable.Invoke(ctx, []llms.MessageContent{
		llms.TextParts(schema.ChatMessageTypeHuman, "What is 1 + 1?"),
	})
	if err != nil {
		panic(err)
	}

	fmt.Println(res)

	// Output:
	// [{human [{What is 1 + 1?}]} {ai [{1 + 1 equals 2.}]}]
}
```

## Conditional Edges

Conditional edges allow you to route to different nodes based on the current state. This is useful for building agents that need to make decisions.

```go
func main() {
	g := graph.NewMessageGraph()

	// Define nodes
	g.AddNode("classifier", func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
		return state, nil
	})
	g.AddNode("handler_a", func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
		return append(state, llms.TextParts(schema.ChatMessageTypeAI, "Handled by A")), nil
	})
	g.AddNode("handler_b", func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
		return append(state, llms.TextParts(schema.ChatMessageTypeAI, "Handled by B")), nil
	})

	// Define routing function
	routeByContent := func(ctx context.Context, state []llms.MessageContent) string {
		for _, msg := range state {
			for _, part := range msg.Parts {
				if textPart, ok := part.(llms.TextContent); ok {
					if strings.Contains(textPart.Text, "option_a") {
						return "route_a"
					}
				}
			}
		}
		return "route_b"
	}

	// Add conditional edge with routing function and mapping
	g.AddConditionalEdges("classifier", routeByContent, map[string]string{
		"route_a": "handler_a",
		"route_b": "handler_b",
	})

	g.AddEdge("handler_a", graph.END)
	g.AddEdge("handler_b", graph.END)
	g.SetEntryPoint("classifier")

	runnable, _ := g.Compile()
	res, _ := runnable.Invoke(context.Background(), []llms.MessageContent{
		llms.TextParts(schema.ChatMessageTypeHuman, "I want option_a"),
	})

	fmt.Println(res)
	// Output: routes to handler_a
}
```

## Max Iterations

To prevent infinite loops in cyclic graphs, you can set a maximum number of iterations. The default is 25.

```go
g := graph.NewMessageGraph()
g.SetMaxIterations(100) // Allow up to 100 iterations
```

When the limit is exceeded, `Invoke` returns `graph.ErrMaxIterationsExceeded`.

## Fan-Out / Fan-In (Parallel Execution)

When multiple edges originate from a single node, the target nodes execute in parallel. Results are merged using a reducer function.

```go
g := graph.NewMessageGraph()

g.AddNode("router", func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
	return state, nil
})
g.AddNode("branch_a", func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
	return append(state, llms.TextParts(schema.ChatMessageTypeAI, "Result A")), nil
})
g.AddNode("branch_b", func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
	return append(state, llms.TextParts(schema.ChatMessageTypeAI, "Result B")), nil
})
g.AddNode("aggregator", func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
	return state, nil
})

// Fan-out: router -> branch_a AND branch_b (parallel)
g.AddEdge("router", "branch_a")
g.AddEdge("router", "branch_b")

// Fan-in: both branches -> aggregator
g.AddEdge("branch_a", "aggregator")
g.AddEdge("branch_b", "aggregator")

g.AddEdge("aggregator", graph.END)
g.SetEntryPoint("router")
```

### Custom Reducer

By default, results from parallel branches are concatenated. You can provide a custom reducer:

```go
g.SetReducer(func(results [][]llms.MessageContent) []llms.MessageContent {
	// Custom merge logic
	var merged []llms.MessageContent
	for _, r := range results {
		merged = append(merged, r...)
	}
	return merged
})
```
