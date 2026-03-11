package graph_test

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

func ExampleMessageGraph() {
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
	g.AddNode(graph.END, func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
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

func TestMessageGraph(t *testing.T) {
	t.Parallel()
	testCases := []struct {
		name           string
		buildGraph     func() *graph.MessageGraph
		inputMessages  []llms.MessageContent
		expectedOutput []llms.MessageContent
		expectedError  error
	}{
		{
			name: "Simple graph",
			buildGraph: func() *graph.MessageGraph {
				g := graph.NewMessageGraph()
				g.AddNode("node1", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return append(state, llms.TextParts(schema.ChatMessageTypeAI, "Node 1")), nil
				})
				g.AddNode("node2", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return append(state, llms.TextParts(schema.ChatMessageTypeAI, "Node 2")), nil
				})
				g.AddEdge("node1", "node2")
				g.AddEdge("node2", graph.END)
				g.SetEntryPoint("node1")
				return g
			},
			inputMessages: []llms.MessageContent{llms.TextParts(schema.ChatMessageTypeHuman, "Input")},
			expectedOutput: []llms.MessageContent{
				llms.TextParts(schema.ChatMessageTypeHuman, "Input"),
				llms.TextParts(schema.ChatMessageTypeAI, "Node 1"),
				llms.TextParts(schema.ChatMessageTypeAI, "Node 2"),
			},
			expectedError: nil,
		},
		{
			name: "Entry point not set",
			buildGraph: func() *graph.MessageGraph {
				g := graph.NewMessageGraph()
				g.AddNode("node1", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return state, nil
				})
				return g
			},
			expectedError: graph.ErrEntryPointNotSet,
		},
		{
			name: "Node not found",
			buildGraph: func() *graph.MessageGraph {
				g := graph.NewMessageGraph()
				g.AddNode("node1", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return state, nil
				})
				g.AddEdge("node1", "node2")
				g.SetEntryPoint("node1")
				return g
			},
			expectedError: fmt.Errorf("%w: node2", graph.ErrNodeNotFound),
		},
		{
			name: "No outgoing edge",
			buildGraph: func() *graph.MessageGraph {
				g := graph.NewMessageGraph()
				g.AddNode("node1", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return state, nil
				})
				g.SetEntryPoint("node1")
				return g
			},
			expectedError: fmt.Errorf("%w: node1", graph.ErrNoOutgoingEdge),
		},
		{
			name: "Error in node function",
			buildGraph: func() *graph.MessageGraph {
				g := graph.NewMessageGraph()
				g.AddNode("node1", func(_ context.Context, _ []llms.MessageContent) ([]llms.MessageContent, error) {
					return nil, errors.New("node error")
				})
				g.AddEdge("node1", graph.END)
				g.SetEntryPoint("node1")
				return g
			},
			expectedError: errors.New("error in node node1: node error"),
		},
		{
			name: "Conditional edge - route to handler_a",
			buildGraph: func() *graph.MessageGraph {
				g := graph.NewMessageGraph()
				g.AddNode("classifier", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return append(state, llms.TextParts(schema.ChatMessageTypeAI, "classified")), nil
				})
				g.AddNode("handler_a", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return append(state, llms.TextParts(schema.ChatMessageTypeAI, "Handler A")), nil
				})
				g.AddNode("handler_b", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return append(state, llms.TextParts(schema.ChatMessageTypeAI, "Handler B")), nil
				})
				g.AddConditionalEdges("classifier", func(_ context.Context, _ []llms.MessageContent) string {
					return "option_a"
				}, map[string]string{
					"option_a": "handler_a",
					"option_b": "handler_b",
				})
				g.AddEdge("handler_a", graph.END)
				g.AddEdge("handler_b", graph.END)
				g.SetEntryPoint("classifier")
				return g
			},
			inputMessages: []llms.MessageContent{llms.TextParts(schema.ChatMessageTypeHuman, "Input")},
			expectedOutput: []llms.MessageContent{
				llms.TextParts(schema.ChatMessageTypeHuman, "Input"),
				llms.TextParts(schema.ChatMessageTypeAI, "classified"),
				llms.TextParts(schema.ChatMessageTypeAI, "Handler A"),
			},
			expectedError: nil,
		},
		{
			name: "Conditional edge - route to handler_b",
			buildGraph: func() *graph.MessageGraph {
				g := graph.NewMessageGraph()
				g.AddNode("classifier", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return append(state, llms.TextParts(schema.ChatMessageTypeAI, "classified")), nil
				})
				g.AddNode("handler_a", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return append(state, llms.TextParts(schema.ChatMessageTypeAI, "Handler A")), nil
				})
				g.AddNode("handler_b", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return append(state, llms.TextParts(schema.ChatMessageTypeAI, "Handler B")), nil
				})
				g.AddConditionalEdges("classifier", func(_ context.Context, _ []llms.MessageContent) string {
					return "option_b"
				}, map[string]string{
					"option_a": "handler_a",
					"option_b": "handler_b",
				})
				g.AddEdge("handler_a", graph.END)
				g.AddEdge("handler_b", graph.END)
				g.SetEntryPoint("classifier")
				return g
			},
			inputMessages: []llms.MessageContent{llms.TextParts(schema.ChatMessageTypeHuman, "Input")},
			expectedOutput: []llms.MessageContent{
				llms.TextParts(schema.ChatMessageTypeHuman, "Input"),
				llms.TextParts(schema.ChatMessageTypeAI, "classified"),
				llms.TextParts(schema.ChatMessageTypeAI, "Handler B"),
			},
			expectedError: nil,
		},
		{
			name: "Conditional edge - invalid condition result",
			buildGraph: func() *graph.MessageGraph {
				g := graph.NewMessageGraph()
				g.AddNode("classifier", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return state, nil
				})
				g.AddNode("handler_a", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return state, nil
				})
				g.AddConditionalEdges("classifier", func(_ context.Context, _ []llms.MessageContent) string {
					return "unknown_route"
				}, map[string]string{
					"option_a": "handler_a",
				})
				g.SetEntryPoint("classifier")
				return g
			},
			inputMessages:  []llms.MessageContent{llms.TextParts(schema.ChatMessageTypeHuman, "Input")},
			expectedOutput: nil,
			expectedError:  fmt.Errorf("%w: classifier (got %q)", graph.ErrInvalidConditionResult, "unknown_route"),
		},
		{
			name: "Max iterations exceeded",
			buildGraph: func() *graph.MessageGraph {
				g := graph.NewMessageGraph()
				g.SetMaxIterations(3)
				g.AddNode("node1", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return state, nil
				})
				g.AddEdge("node1", "node1") // cycle
				g.SetEntryPoint("node1")
				return g
			},
			inputMessages:  []llms.MessageContent{llms.TextParts(schema.ChatMessageTypeHuman, "Input")},
			expectedOutput: nil,
			expectedError:  fmt.Errorf("%w: 3", graph.ErrMaxIterationsExceeded),
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			g := tc.buildGraph()
			runnable, err := g.Compile()
			if err != nil {
				if tc.expectedError == nil || !errors.Is(err, tc.expectedError) {
					t.Fatalf("unexpected compile error: %v", err)
				}
				return
			}

			output, err := runnable.Invoke(context.Background(), tc.inputMessages)
			if err != nil {
				if tc.expectedError == nil || err.Error() != tc.expectedError.Error() {
					t.Fatalf("unexpected invoke error: '%v', expected '%v'", err, tc.expectedError)
				}
				return
			}

			if tc.expectedError != nil {
				t.Fatalf("expected error %v, but got nil", tc.expectedError)
			}

			if len(output) != len(tc.expectedOutput) {
				t.Fatalf("expected output length %d, but got %d", len(tc.expectedOutput), len(output))
			}

			for i, msg := range output {
				got := fmt.Sprint(msg)
				expected := fmt.Sprint(tc.expectedOutput[i])
				if got != expected {
					t.Errorf("expected output[%d] content %q, but got %q", i, expected, got)
				}
			}
		})
	}
}

func TestFanOutExecution(t *testing.T) {
	t.Parallel()

	g := graph.NewMessageGraph()
	g.AddNode("router", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
		return state, nil
	})
	g.AddNode("branch_a", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
		return append(state, llms.TextParts(schema.ChatMessageTypeAI, "Branch A")), nil
	})
	g.AddNode("branch_b", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
		return append(state, llms.TextParts(schema.ChatMessageTypeAI, "Branch B")), nil
	})
	g.AddNode("aggregator", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
		return append(state, llms.TextParts(schema.ChatMessageTypeAI, "Aggregated")), nil
	})
	g.AddEdge("router", "branch_a")
	g.AddEdge("router", "branch_b")
	g.AddEdge("branch_a", "aggregator")
	g.AddEdge("branch_b", "aggregator")
	g.AddEdge("aggregator", graph.END)
	g.SetEntryPoint("router")

	runnable, err := g.Compile()
	if err != nil {
		t.Fatalf("failed to compile: %v", err)
	}

	result, err := runnable.Invoke(context.Background(), []llms.MessageContent{
		llms.TextParts(schema.ChatMessageTypeHuman, "Input"),
	})
	if err != nil {
		t.Fatalf("failed to invoke: %v", err)
	}

	// Check that we have results from both branches (order may vary)
	resultStr := fmt.Sprint(result)
	if !stringContains(resultStr, "Branch A") {
		t.Errorf("expected result to contain 'Branch A', got: %s", resultStr)
	}
	if !stringContains(resultStr, "Branch B") {
		t.Errorf("expected result to contain 'Branch B', got: %s", resultStr)
	}
	if !stringContains(resultStr, "Aggregated") {
		t.Errorf("expected result to contain 'Aggregated', got: %s", resultStr)
	}
}

func TestCustomReducer(t *testing.T) {
	t.Parallel()

	g := graph.NewMessageGraph()

	// Custom reducer that only keeps the first result
	g.SetReducer(func(results [][]llms.MessageContent) []llms.MessageContent {
		if len(results) > 0 {
			return results[0]
		}
		return nil
	})

	g.AddNode("router", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
		return state, nil
	})
	g.AddNode("branch_a", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
		return append(state, llms.TextParts(schema.ChatMessageTypeAI, "Branch A")), nil
	})
	g.AddNode("branch_b", func(_ context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
		return append(state, llms.TextParts(schema.ChatMessageTypeAI, "Branch B")), nil
	})
	g.AddEdge("router", "branch_a")
	g.AddEdge("router", "branch_b")
	g.AddEdge("branch_a", graph.END)
	g.AddEdge("branch_b", graph.END)
	g.SetEntryPoint("router")

	runnable, err := g.Compile()
	if err != nil {
		t.Fatalf("failed to compile: %v", err)
	}

	result, err := runnable.Invoke(context.Background(), []llms.MessageContent{
		llms.TextParts(schema.ChatMessageTypeHuman, "Input"),
	})
	if err != nil {
		t.Fatalf("failed to invoke: %v", err)
	}

	// With custom reducer, we should only have one branch result
	resultStr := fmt.Sprint(result)
	hasBranchA := stringContains(resultStr, "Branch A")
	hasBranchB := stringContains(resultStr, "Branch B")

	// Should have exactly one branch, not both
	if hasBranchA && hasBranchB {
		t.Errorf("expected only one branch result with custom reducer, got both: %s", resultStr)
	}
	if !hasBranchA && !hasBranchB {
		t.Errorf("expected at least one branch result, got: %s", resultStr)
	}
}

func stringContains(s, substr string) bool {
	for i := 0; i <= len(s)-len(substr); i++ {
		if s[i:i+len(substr)] == substr {
			return true
		}
	}
	return false
}
